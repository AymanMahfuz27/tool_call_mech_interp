"""
Comprehensive test-set evaluation for the fine-tuned model.

Architecture: Runs the fine-tuned model on the held-out test set and computes detailed
metrics broken down by tool type. This goes beyond aggregate accuracy to check whether
the model has learned a genuine decision boundary or is exploiting surface-level shortcuts
(e.g., always predicting tool_call when numbers appear).

The per-tool-type breakdown is critical for interpretability: if the model nails calculator
queries but fails on datetime, that tells us something specific about which circuits
generalize. Calibration metrics (mean confidence for correct vs incorrect) reveal
whether the model's logit gap is meaningful or if it's confidently wrong.

Ownership: Called after training completes, before interpretability analysis begins.
Consumes test_loader and raw test_examples (with tool_type metadata for grouping).
"""

from collections import defaultdict

import numpy as np
import torch
from torch.amp import autocast
from torch.utils.data import DataLoader
from transformers import GPT2LMHeadModel, PreTrainedTokenizerFast

from configs.experiment_config import ExperimentConfig
from data.token_utils import get_decision_token_ids


def evaluate_test_set(
    model: GPT2LMHeadModel,
    tokenizer: PreTrainedTokenizerFast,
    test_loader: DataLoader,
    config: ExperimentConfig,
) -> dict:
    """Run full evaluation on the test set.

    Pre: model is in eval mode; test_loader yields batches with input_ids, attention_mask, labels.
    Post: returns dict with keys {accuracy, tool_accuracy, no_tool_accuracy,
          confusion_matrix, calibration}.

    The confusion matrix is a 2x2 dict: {predicted_tool: {true_tool: N, true_no_tool: N}, ...}
    Calibration contains mean_confidence_correct and mean_confidence_incorrect.
    """
    if not len(test_loader):
        raise ValueError("test_loader is empty")

    device = next(model.parameters()).device
    token_ids = get_decision_token_ids(tokenizer)
    tool_call_id = token_ids[config.model.tool_call_token]
    no_tool_id = token_ids[config.model.no_tool_token]

    # Accumulators
    correct = 0
    total = 0
    tool_correct = 0
    tool_total = 0
    no_tool_correct = 0
    no_tool_total = 0

    # Confusion matrix: cm[true_class][predicted_class]
    cm = {"tool_call": {"tool_call": 0, "no_tool": 0},
          "no_tool": {"tool_call": 0, "no_tool": 0}}

    # Calibration: collect confidence of correct class for each prediction
    confidences_correct = []
    confidences_incorrect = []

    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with autocast("cuda", enabled=config.train.fp16):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )

            logits = outputs.logits
            batch_size = input_ids.shape[0]

            for i in range(batch_size):
                label_mask = labels[i] != -100
                if not label_mask.any():
                    continue

                decision_pos = label_mask.nonzero(as_tuple=False)[-1].item()
                true_label = labels[i, decision_pos].item()

                # Logits at position before decision token predict that token
                logit_pos = decision_pos - 1
                if logit_pos < 0:
                    continue

                tool_logit = logits[i, logit_pos, tool_call_id].float()
                no_tool_logit = logits[i, logit_pos, no_tool_id].float()

                # Softmax over just the two decision logits
                probs = torch.softmax(
                    torch.tensor([tool_logit, no_tool_logit]), dim=0,
                )
                prob_tool = probs[0].item()
                prob_no_tool = probs[1].item()

                predicted = tool_call_id if tool_logit > no_tool_logit else no_tool_id
                is_correct = predicted == true_label
                total += 1
                correct += int(is_correct)

                # Confidence of the correct class
                correct_prob = prob_tool if true_label == tool_call_id else prob_no_tool
                if is_correct:
                    confidences_correct.append(correct_prob)
                else:
                    confidences_incorrect.append(correct_prob)

                # Per-class accuracy and confusion matrix
                true_class = "tool_call" if true_label == tool_call_id else "no_tool"
                pred_class = "tool_call" if predicted == tool_call_id else "no_tool"
                cm[true_class][pred_class] += 1

                if true_label == tool_call_id:
                    tool_total += 1
                    tool_correct += int(is_correct)
                else:
                    no_tool_total += 1
                    no_tool_correct += int(is_correct)

    return {
        "accuracy": correct / max(total, 1),
        "tool_accuracy": tool_correct / max(tool_total, 1),
        "no_tool_accuracy": no_tool_correct / max(no_tool_total, 1),
        "n_examples": total,
        "confusion_matrix": cm,
        "calibration": {
            "mean_confidence_correct": float(np.mean(confidences_correct)) if confidences_correct else 0.0,
            "mean_confidence_incorrect": float(np.mean(confidences_incorrect)) if confidences_incorrect else 0.0,
            "n_correct": len(confidences_correct),
            "n_incorrect": len(confidences_incorrect),
        },
    }


def evaluate_by_tool_type(
    model: GPT2LMHeadModel,
    tokenizer: PreTrainedTokenizerFast,
    test_examples: list,
    config: ExperimentConfig,
) -> dict[str, dict]:
    """Evaluate accuracy broken down by tool type.

    Pre: each element of test_examples is a dict with keys {input_ids, attention_mask,
         labels, tool_type}. model is in eval mode.
    Post: returns {tool_type: {accuracy, n_examples, tool_acc, no_tool_acc}} for each
          tool type present in the data.

    Grouping by tool type reveals whether the model has learned type-specific circuits
    or a single general decision boundary. Large accuracy gaps across types suggest
    the former, which has richer interpretability implications.
    """
    if not test_examples:
        raise ValueError("test_examples is empty")

    device = next(model.parameters()).device
    token_ids = get_decision_token_ids(tokenizer)
    tool_call_id = token_ids[config.model.tool_call_token]
    no_tool_id = token_ids[config.model.no_tool_token]

    # Group examples by tool_type
    groups: dict[str, list] = defaultdict(list)
    for ex in test_examples:
        tool_type = ex.get("tool_type")
        if tool_type is None:
            raise ValueError("Each test example must have a 'tool_type' key")
        groups[tool_type].append(ex)

    results = {}
    model.eval()

    with torch.no_grad():
        for tool_type, examples in groups.items():
            correct = 0
            tool_correct = 0
            tool_total = 0
            no_tool_correct = 0
            no_tool_total = 0

            for ex in examples:
                input_ids = ex["input_ids"].unsqueeze(0).to(device)
                attention_mask = ex["attention_mask"].unsqueeze(0).to(device)
                labels = ex["labels"]

                with autocast("cuda", enabled=config.train.fp16):
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)

                logits = outputs.logits[0]  # (seq_len, vocab_size)

                label_mask = labels != -100
                if not label_mask.any():
                    continue

                decision_pos = label_mask.nonzero(as_tuple=False)[-1].item()
                true_label = labels[decision_pos].item()

                logit_pos = decision_pos - 1
                if logit_pos < 0:
                    continue

                tool_logit = logits[logit_pos, tool_call_id]
                no_tool_logit = logits[logit_pos, no_tool_id]
                predicted = tool_call_id if tool_logit > no_tool_logit else no_tool_id
                is_correct = predicted == true_label
                correct += int(is_correct)

                if true_label == tool_call_id:
                    tool_total += 1
                    tool_correct += int(is_correct)
                else:
                    no_tool_total += 1
                    no_tool_correct += int(is_correct)

            n = len(examples)
            results[tool_type] = {
                "accuracy": correct / max(n, 1),
                "n_examples": n,
                "tool_acc": tool_correct / max(tool_total, 1),
                "no_tool_acc": no_tool_correct / max(no_tool_total, 1),
            }

    return results


def compute_decision_confidence(
    model: GPT2LMHeadModel,
    tokenizer: PreTrainedTokenizerFast,
    examples: list,
    config: ExperimentConfig,
) -> np.ndarray:
    """Compute the model's confidence in the correct class for each example.

    Pre: each element of examples has keys {input_ids, attention_mask, labels}.
         model is in eval mode.
    Post: returns np.ndarray of shape (len(examples),) with values in [0, 1].
          Each value is softmax(tool_logit, no_tool_logit)[correct_class].

    Low-confidence examples sit near the decision boundary and are the most
    informative targets for activation patching — they're where small circuit
    perturbations are most likely to flip the prediction.
    """
    if not examples:
        raise ValueError("examples list is empty")

    device = next(model.parameters()).device
    token_ids = get_decision_token_ids(tokenizer)
    tool_call_id = token_ids[config.model.tool_call_token]
    no_tool_id = token_ids[config.model.no_tool_token]

    confidences = []
    model.eval()

    with torch.no_grad():
        for ex in examples:
            input_ids = ex["input_ids"].unsqueeze(0).to(device)
            attention_mask = ex["attention_mask"].unsqueeze(0).to(device)
            labels = ex["labels"]

            with autocast("cuda", enabled=config.train.fp16):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)

            logits = outputs.logits[0]

            label_mask = labels != -100
            if not label_mask.any():
                # No decision position found — assign zero confidence
                confidences.append(0.0)
                continue

            decision_pos = label_mask.nonzero(as_tuple=False)[-1].item()
            true_label = labels[decision_pos].item()

            logit_pos = decision_pos - 1
            if logit_pos < 0:
                confidences.append(0.0)
                continue

            tool_logit = logits[logit_pos, tool_call_id].float()
            no_tool_logit = logits[logit_pos, no_tool_id].float()

            probs = torch.softmax(torch.tensor([tool_logit, no_tool_logit]), dim=0)
            correct_prob = probs[0].item() if true_label == tool_call_id else probs[1].item()
            confidences.append(correct_prob)

    return np.array(confidences)

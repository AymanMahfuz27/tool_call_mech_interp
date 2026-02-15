"""
Training dynamics analysis: track when the tool-calling circuit emerges.

Retrains the model from scratch, saving checkpoints at regular intervals.
For each checkpoint, runs a quick activation patching analysis on L6H4 and
the other top heads to measure when they become important.

Usage: python scripts/training_dynamics.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import transformer_lens
from torch.amp import autocast, GradScaler
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from configs.experiment_config import CONFIG
from data.synthetic_generator import generate_dataset, format_decision_prompt
from data.token_utils import setup_tokenizer, extend_model_embeddings
from data.dataset_loader import create_dataloaders
from finetune.model_utils import init_model_and_tokenizer
from analysis.activation_patching import run_activation_patching, generate_patching_pairs, PatchingPair
from utils.logging_utils import setup_logger
from utils.memory_utils import clear_gpu_cache

logger = setup_logger("training_dynamics", CONFIG.paths.logs_dir)


def quick_patching(model_state, tokenizer, patching_pairs, device):
    """Run quick patching on a few key heads using a HF model converted to TransformerLens."""
    from transformers import GPT2LMHeadModel

    # Create a fresh HF model and load the checkpoint state
    hf_model = GPT2LMHeadModel.from_pretrained(
        CONFIG.model.model_name,
        local_files_only=True,
    )
    hf_model.resize_token_embeddings(len(tokenizer))
    hf_model.load_state_dict(model_state)
    hf_model.cpu()
    hf_model.eval()

    tl_model = transformer_lens.HookedTransformer.from_pretrained(
        CONFIG.model.tl_model_name,
        hf_model=hf_model,
        tokenizer=tokenizer,
        device=device,
        local_files_only=True,
    )
    tl_model.eval()

    # Run patching with fewer pairs for speed
    scores = run_activation_patching(tl_model, patching_pairs, tokenizer, CONFIG)

    del tl_model, hf_model
    clear_gpu_cache()

    return scores


def measure_accuracy(model, tokenizer, test_prompts, device):
    """Quick accuracy check on a few test examples."""
    tool_token_id = tokenizer.convert_tokens_to_ids(CONFIG.model.tool_call_token)
    no_tool_token_id = tokenizer.convert_tokens_to_ids(CONFIG.model.no_tool_token)

    correct = 0
    total = 0
    model.eval()

    with torch.no_grad():
        for prompt, expected_tool in test_prompts:
            tokens = tokenizer(prompt, return_tensors="pt").to(device)
            outputs = model(**tokens)
            logits = outputs.logits[:, -1, :]
            pred_tool = logits[:, tool_token_id].item() > logits[:, no_tool_token_id].item()
            if pred_tool == expected_tool:
                correct += 1
            total += 1

    return correct / total if total > 0 else 0.0


def main():
    logger.info("=== Training Dynamics Analysis ===")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Generate dataset
    examples = generate_dataset()
    model, tokenizer = init_model_and_tokenizer(CONFIG)
    train_loader, val_loader, test_loader = create_dataloaders(examples, tokenizer)

    # Prepare patching pairs (use fewer for speed — 15 instead of 50)
    patching_pairs = generate_patching_pairs(n=15, seed=CONFIG.data.seed)

    # Prepare quick test set for accuracy tracking
    tool_token_id = tokenizer.convert_tokens_to_ids(CONFIG.model.tool_call_token)
    no_tool_token_id = tokenizer.convert_tokens_to_ids(CONFIG.model.no_tool_token)

    test_prompts = []
    for e in examples[:100]:
        is_tool = e.label == "tool_call"
        test_prompts.append((format_decision_prompt(e.prompt), is_tool))

    # Training setup
    model.to(device)
    if CONFIG.train.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=CONFIG.train.lr, weight_decay=CONFIG.train.weight_decay,
    )
    accum_steps = CONFIG.train.gradient_accumulation_steps
    total_steps = len(train_loader) * CONFIG.train.epochs // accum_steps
    warmup_steps = int(total_steps * CONFIG.train.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = GradScaler(enabled=CONFIG.train.fp16)

    # Checkpoint intervals: every 100 optimizer steps + end of each epoch
    checkpoint_every = 100
    global_step = 0
    dynamics = []

    # Key heads to track
    key_heads = [(6, 4), (5, 10), (11, 7), (11, 8), (10, 5)]

    # Measure at step 0 (before any training)
    logger.info("Measuring step 0 (untrained)...")
    step0_scores = quick_patching(
        model.state_dict(), tokenizer, patching_pairs, device,
    )
    step0_acc = measure_accuracy(model, tokenizer, test_prompts[:50], device)

    dynamics.append({
        "step": 0,
        "epoch": 0,
        "accuracy": round(step0_acc, 4),
        "head_scores": {
            f"L{l}H{h}": round(float(step0_scores[l, h]), 4)
            for l, h in key_heads
        },
        "max_patching_score": round(float(step0_scores.max()), 4),
        "top_head": f"L{np.unravel_index(step0_scores.argmax(), step0_scores.shape)[0]}H{np.unravel_index(step0_scores.argmax(), step0_scores.shape)[1]}",
    })
    logger.info("  Step 0: acc=%.2f, max_score=%.4f, top=%s",
                step0_acc, step0_scores.max(),
                dynamics[-1]["top_head"])

    # Training loop
    for epoch in range(CONFIG.train.epochs):
        model.train()
        logger.info("Epoch %d/%d", epoch + 1, CONFIG.train.epochs)

        for batch_idx, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}")):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with autocast("cuda", enabled=CONFIG.train.fp16):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss / accum_steps

            scaler.scale(loss).backward()

            if (batch_idx + 1) % accum_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG.train.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                # Periodic measurement
                if global_step % checkpoint_every == 0:
                    logger.info("Measuring at step %d...", global_step)

                    scores = quick_patching(
                        model.state_dict(), tokenizer, patching_pairs, device,
                    )
                    acc = measure_accuracy(model, tokenizer, test_prompts[:50], device)

                    entry = {
                        "step": global_step,
                        "epoch": epoch + 1,
                        "accuracy": round(acc, 4),
                        "head_scores": {
                            f"L{l}H{h}": round(float(scores[l, h]), 4)
                            for l, h in key_heads
                        },
                        "max_patching_score": round(float(scores.max()), 4),
                        "top_head": f"L{np.unravel_index(scores.argmax(), scores.shape)[0]}H{np.unravel_index(scores.argmax(), scores.shape)[1]}",
                    }
                    dynamics.append(entry)
                    logger.info(
                        "  Step %d: acc=%.2f, L6H4=%.4f, max=%.4f (%s)",
                        global_step, acc,
                        scores[6, 4], scores.max(), entry["top_head"],
                    )

                    # Save intermediate results
                    output_path = CONFIG.paths.results_dir / "training_dynamics.json"
                    with open(output_path, "w") as f:
                        json.dump(dynamics, f, indent=2)

                    model.to(device)
                    model.train()

    # Final measurement
    logger.info("Final measurement at step %d...", global_step)
    final_scores = quick_patching(
        model.state_dict(), tokenizer, patching_pairs, device,
    )
    final_acc = measure_accuracy(model, tokenizer, test_prompts[:50], device)
    dynamics.append({
        "step": global_step,
        "epoch": CONFIG.train.epochs,
        "accuracy": round(final_acc, 4),
        "head_scores": {
            f"L{l}H{h}": round(float(final_scores[l, h]), 4)
            for l, h in key_heads
        },
        "max_patching_score": round(float(final_scores.max()), 4),
        "top_head": f"L{np.unravel_index(final_scores.argmax(), final_scores.shape)[0]}H{np.unravel_index(final_scores.argmax(), final_scores.shape)[1]}",
        "is_final": True,
    })

    output_path = CONFIG.paths.results_dir / "training_dynamics.json"
    with open(output_path, "w") as f:
        json.dump(dynamics, f, indent=2)

    logger.info("Training dynamics saved to %s", output_path)
    logger.info("Total checkpoints: %d", len(dynamics))


if __name__ == "__main__":
    main()

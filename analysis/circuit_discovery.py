"""
Circuit synthesis and ablation validation.

Architecture: Combines results from activation patching, DLA, and SAE analysis to propose
a minimal "tool-calling circuit" — a small subset of attention heads and features that
are sufficient to explain the model's tool-calling behavior. The circuit is validated by
ablation: we zero out all non-circuit components and measure how much performance degrades.

A successful circuit should:
  1. Use <30 of the 144 total heads (parsimony)
  2. Retain >80% of full model accuracy when non-circuit components are ablated (sufficiency)
  3. Show significant performance drop when circuit components are ablated (necessity)

This follows the methodology from Wang et al. "Interpretability in the Wild" (2022) adapted
for our tool-calling domain. The key adaptation is that we use a combination of patching
importance and DLA scores to identify circuit members, rather than relying on either alone.

Ownership: This is the final analysis module — it consumes outputs from activation_patching,
logit_attribution, and sae_features, and produces the definitive circuit description
saved as JSON for the paper and visualizations.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from jaxtyping import Float
from torch import Tensor
from transformer_lens import HookedTransformer
from transformers import PreTrainedTokenizerFast

from configs.experiment_config import ExperimentConfig, CONFIG
from utils.memory_utils import clear_gpu_cache

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Circuit identification
# ---------------------------------------------------------------------------

def identify_circuit_heads(
    patching_scores: np.ndarray,
    dla_scores: np.ndarray,
    threshold_percentile: float = 90,
    max_circuit_heads: int = CONFIG.analysis.max_circuit_heads,
) -> list[tuple[int, int]]:
    """Identify circuit heads by combining patching and DLA importance rankings.

    Pre: patching_scores and dla_scores have shape (n_layers, n_heads);
         threshold_percentile in (0, 100]; max_circuit_heads >= 1.
    Post: returns a list of (layer, head) tuples, sorted by combined importance,
          with len <= max_circuit_heads.

    Combination strategy: rank each head by patching score and by |DLA score|
    independently, then use the geometric mean of ranks as the combined score.
    Geometric mean rewards heads that rank well on *both* metrics rather than
    excelling on just one — this selects for heads that are both causally important
    (patching) and directly contribute to the output (DLA).
    """
    if patching_scores.shape != dla_scores.shape:
        raise ValueError(
            f"Score shapes must match: patching={patching_scores.shape}, "
            f"dla={dla_scores.shape}"
        )
    if not (0 < threshold_percentile <= 100):
        raise ValueError(f"threshold_percentile must be in (0, 100], got {threshold_percentile}")
    if max_circuit_heads < 1:
        raise ValueError(f"max_circuit_heads must be >= 1, got {max_circuit_heads}")

    n_layers, n_heads = patching_scores.shape

    # Flatten to 1D for ranking
    flat_patching = patching_scores.ravel()
    flat_dla = np.abs(dla_scores.ravel())

    # Rank: higher score = lower (better) rank. argsort of argsort gives rank.
    patching_ranks = _compute_ranks(flat_patching)
    dla_ranks = _compute_ranks(flat_dla)

    # Geometric mean of ranks (lower = better)
    combined = np.sqrt(patching_ranks * dla_ranks)

    # Threshold: keep heads in the top percentile of combined scores
    # Lower combined rank = better, so threshold is at the (100 - percentile) quantile
    rank_threshold = np.percentile(combined, 100 - threshold_percentile)
    candidates = np.where(combined <= rank_threshold)[0]

    # Sort candidates by combined score (best first) and cap at max_circuit_heads
    candidates = candidates[np.argsort(combined[candidates])]
    candidates = candidates[:max_circuit_heads]

    # Convert flat indices back to (layer, head)
    circuit = [(int(idx // n_heads), int(idx % n_heads)) for idx in candidates]

    logger.info(
        "Identified %d circuit heads (threshold_percentile=%.1f, max=%d)",
        len(circuit), threshold_percentile, max_circuit_heads,
    )

    return circuit


def _compute_ranks(scores: np.ndarray) -> np.ndarray:
    """Convert scores to ranks where rank 1 = highest score.

    Pre: scores is a 1D array.
    Post: returns 1D array of same shape with integer ranks starting at 1.
    """
    # argsort gives indices that would sort ascending; we want descending
    order = np.argsort(-scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


# ---------------------------------------------------------------------------
# Ablation hooks
# ---------------------------------------------------------------------------

def _make_zero_ablation_hook(
    target_heads: set[tuple[int, int]],
    layer: int,
    ablate_circuit: bool,
) -> Callable:
    """Return a hook that zeroes out attention head outputs.

    If ablate_circuit=True: zero heads that ARE in target_heads (necessity test).
    If ablate_circuit=False: zero heads that are NOT in target_heads (sufficiency test).
    """
    n_heads_in_layer = {h for (l, h) in target_heads if l == layer}

    def hook_fn(
        activation: Float[Tensor, "batch pos head d_head"],
        hook,
    ) -> Float[Tensor, "batch pos head d_head"]:
        n_heads = activation.shape[2]
        for head in range(n_heads):
            in_circuit = head in n_heads_in_layer
            should_zero = (ablate_circuit and in_circuit) or (not ablate_circuit and not in_circuit)
            if should_zero:
                activation[:, :, head, :] = 0.0
        return activation

    return hook_fn


# ---------------------------------------------------------------------------
# Ablation experiments
# ---------------------------------------------------------------------------

def _run_ablation(
    model: HookedTransformer,
    circuit_heads: list[tuple[int, int]],
    test_cases: list[dict],
    tokenizer: PreTrainedTokenizerFast,
    ablate_circuit: bool,
    config: ExperimentConfig = CONFIG,
) -> dict:
    """Core ablation logic shared by ablate_non_circuit and ablate_circuit.

    Runs the model with specific heads zeroed out and measures classification performance.
    Returns accuracy and mean logit difference.
    """
    device = next(model.parameters()).device
    circuit_set = set(circuit_heads)
    parsed_cases = _validate_ablation_cases(test_cases, config)

    tool_token_id = tokenizer.convert_tokens_to_ids(config.model.tool_call_token)
    no_tool_token_id = tokenizer.convert_tokens_to_ids(config.model.no_tool_token)

    if tool_token_id == tokenizer.unk_token_id:
        raise ValueError(f"Tool call token '{config.model.tool_call_token}' not in tokenizer")

    # Build hooks for all layers
    fwd_hooks = []
    for layer in range(config.model.n_layers):
        hook_name = f"blocks.{layer}.attn.hook_z"
        hook_fn = _make_zero_ablation_hook(circuit_set, layer, ablate_circuit)
        fwd_hooks.append((hook_name, hook_fn))

    logit_diffs = []
    correct = 0
    total = 0

    for prompt, is_tool in parsed_cases:
        tokens = tokenizer(prompt, return_tensors="pt").to(device)
        logits = model.run_with_hooks(tokens["input_ids"], fwd_hooks=fwd_hooks)

        last_logits = logits[:, -1, :]
        tool_logit = last_logits[:, tool_token_id].item()
        no_tool_logit = last_logits[:, no_tool_token_id].item()
        diff = tool_logit - no_tool_logit
        logit_diffs.append(diff)

        predicted_tool = diff > 0

        if is_tool == predicted_tool:
            correct += 1
        total += 1

    clear_gpu_cache()

    accuracy = correct / total if total > 0 else 0.0
    return {
        "accuracy": accuracy,
        "mean_logit_diff": float(np.mean(logit_diffs)),
        "std_logit_diff": float(np.std(logit_diffs)),
        "n_correct": correct,
        "n_total": total,
    }


def _validate_ablation_cases(
    test_cases: list[dict],
    config: ExperimentConfig,
) -> list[tuple[str, bool]]:
    """Validate and normalize ablation inputs.

    Each case must be a dict with:
      - prompt: unlabeled inference prompt ending with "Assistant:"
      - is_tool: bool ground-truth label
    """
    if not test_cases:
        raise ValueError("test_cases must be non-empty")

    parsed: list[tuple[str, bool]] = []
    for i, case in enumerate(test_cases):
        if not isinstance(case, dict):
            raise TypeError(
                f"Each test case must be a dict, got {type(case).__name__} at index {i}"
            )

        prompt = case.get("prompt")
        is_tool = case.get("is_tool")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Case {i} has invalid prompt: {prompt!r}")
        if not isinstance(is_tool, bool):
            raise ValueError(f"Case {i} has invalid is_tool label: {is_tool!r}")
        if (
            config.model.tool_call_token in prompt
            or config.model.no_tool_token in prompt
        ):
            raise ValueError(
                f"Case {i} prompt contains a decision token. "
                "Ablation prompts must be unlabeled to avoid leakage."
            )

        parsed.append((prompt, is_tool))

    return parsed


def ablate_non_circuit(
    model: HookedTransformer,
    circuit_heads: list[tuple[int, int]],
    test_cases: list[dict],
    tokenizer: PreTrainedTokenizerFast,
    config: ExperimentConfig = CONFIG,
) -> dict:
    """Zero out all non-circuit heads and measure retained performance (sufficiency test).

    Pre: circuit_heads is non-empty; test_cases is non-empty.
    Post: returns dict with accuracy, logit_diff stats, and comparison to full model.

    A good circuit retains >80% accuracy when all other heads are ablated, showing
    the circuit is sufficient for the task.
    """
    if not circuit_heads:
        raise ValueError("circuit_heads must be non-empty")
    if not test_cases:
        raise ValueError("test_cases must be non-empty")

    logger.info("Running sufficiency test: ablating %d non-circuit heads",
                config.model.n_layers * config.model.n_heads - len(circuit_heads))

    result = _run_ablation(model, circuit_heads, test_cases, tokenizer,
                           ablate_circuit=False, config=config)
    result["test_type"] = "sufficiency"
    result["n_circuit_heads"] = len(circuit_heads)
    result["n_ablated_heads"] = (
        config.model.n_layers * config.model.n_heads - len(circuit_heads)
    )
    return result


def ablate_circuit(
    model: HookedTransformer,
    circuit_heads: list[tuple[int, int]],
    test_cases: list[dict],
    tokenizer: PreTrainedTokenizerFast,
    config: ExperimentConfig = CONFIG,
) -> dict:
    """Zero out only the circuit heads and measure performance drop (necessity test).

    Pre: circuit_heads is non-empty; test_cases is non-empty.
    Post: returns dict with accuracy and logit_diff stats.

    A meaningful circuit should cause significant performance degradation when ablated,
    showing the circuit is necessary for the task.
    """
    if not circuit_heads:
        raise ValueError("circuit_heads must be non-empty")
    if not test_cases:
        raise ValueError("test_cases must be non-empty")

    logger.info("Running necessity test: ablating %d circuit heads", len(circuit_heads))

    result = _run_ablation(model, circuit_heads, test_cases, tokenizer,
                           ablate_circuit=True, config=config)
    result["test_type"] = "necessity"
    result["n_circuit_heads"] = len(circuit_heads)
    return result


# ---------------------------------------------------------------------------
# Results synthesis
# ---------------------------------------------------------------------------

def synthesize_results(
    patching_scores: np.ndarray,
    dla_scores: np.ndarray,
    sae_results: dict,
    circuit_heads: list[tuple[int, int]],
    ablation_results: dict,
) -> dict:
    """Combine all analysis streams into a single comprehensive results dictionary.

    Pre: all inputs are valid outputs from their respective analysis functions.
    Post: returns a dict suitable for JSON serialization (via save_results) containing:
        - circuit_heads with per-head importance scores
        - ablation_metrics from both sufficiency and necessity tests
        - top_sae_features from feature analysis
        - summary_statistics for quick reference
    """
    # Build per-head detail list with both scores
    head_details = []
    for layer, head in circuit_heads:
        head_details.append({
            "layer": layer,
            "head": head,
            "patching_importance": float(patching_scores[layer, head]),
            "dla_score": float(dla_scores[layer, head]),
        })

    # Sort by patching importance for readability
    head_details.sort(key=lambda h: h["patching_importance"], reverse=True)

    # Summary statistics
    total_heads = patching_scores.shape[0] * patching_scores.shape[1]
    sufficiency_acc = ablation_results.get("sufficiency", {}).get("accuracy", None)
    necessity_acc = ablation_results.get("necessity", {}).get("accuracy", None)

    summary = {
        "n_circuit_heads": len(circuit_heads),
        "total_heads": total_heads,
        "circuit_fraction": len(circuit_heads) / total_heads,
        "sufficiency_accuracy": sufficiency_acc,
        "necessity_accuracy": necessity_acc,
        "mean_patching_importance": float(np.mean([h["patching_importance"] for h in head_details])),
        "mean_dla_score": float(np.mean([h["dla_score"] for h in head_details])),
    }

    return {
        "circuit_heads": head_details,
        "ablation_metrics": ablation_results,
        "top_sae_features": sae_results.get("top_features", []),
        "sae_layer": sae_results.get("layer", None),
        "summary": summary,
        "patching_scores": patching_scores.tolist(),
        "dla_scores": dla_scores.tolist(),
    }


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_results(results: dict, path: Path) -> None:
    """Save analysis results to a JSON file.

    Pre: path is a writable file path (parent directory must exist or be creatable).
    Post: results are written as formatted JSON. numpy arrays are converted to lists.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # numpy arrays should already be converted to lists by synthesize_results,
    # but handle any stragglers with a custom encoder
    class _NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return super().default(obj)

    with open(path, "w") as f:
        json.dump(results, f, indent=2, cls=_NumpyEncoder)

    logger.info("Saved results to %s", path)

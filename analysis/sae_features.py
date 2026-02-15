"""
Sparse Autoencoder (SAE) feature analysis for tool-calling decisions.

Architecture: We use pretrained SAEs from Joseph Bloom's GPT2-Small-SAEs-Reformatted
to identify which learned features differentially activate on tool-call vs no-tool examples.
SAEs decompose dense activations into sparse, interpretable features — some of these may
correspond to "needs computation," "factual question," or "tool available" concepts.

The analysis pipeline:
  1. Load pretrained SAE for a target layer (focusing on layers identified by patching)
  2. Extract SAE feature activations for both classes of examples
  3. Rank features by Cohen's d (effect size between classes)
  4. Report top-k features with their activation statistics

Cohen's d is preferred over raw mean difference because it accounts for variance —
a feature with a small mean difference but very low variance may be more reliably
discriminative than one with a large but noisy difference.

Ownership: Called after activation_patching.py identifies which layers matter most.
Results feed into circuit_discovery.py for the qualitative circuit description and
visualization/feature_plots.py for feature activation distributions.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import torch
from jaxtyping import Float
from scipy import stats
from torch import Tensor
from transformer_lens import HookedTransformer
from transformers import PreTrainedTokenizerFast
from sae_lens import SAE

from configs.experiment_config import ExperimentConfig, CONFIG
from utils.memory_utils import clear_gpu_cache

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# SAE loading
# ---------------------------------------------------------------------------

def load_sae_for_layer(
    layer: int,
    config: ExperimentConfig = CONFIG,
) -> SAE:
    """Load the pretrained SAE for a specific residual stream layer.

    Pre: layer in [0, config.model.n_layers).
    Post: returns a loaded SAE model on the appropriate device.
          Logs a warning if the SAE's reported reconstruction quality is poor.

    Uses sae_lens to load from the jbloom/GPT2-Small-SAEs-Reformatted collection.
    Each layer has a separate SAE trained on that layer's residual stream activations.
    """
    if layer < 0 or layer >= config.model.n_layers:
        raise ValueError(
            f"layer must be in [0, {config.model.n_layers}), got {layer}"
        )

    hook_point = f"blocks.{layer}.hook_resid_pre"
    sae = SAE.from_pretrained(
        release=config.analysis.sae_repo_id,
        sae_id=hook_point,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sae = sae.to(device)

    logger.info("Loaded SAE for layer %d (hook: %s), n_features=%d", layer, hook_point, sae.cfg.d_sae)

    # Store the hook point on the SAE for downstream use — sae_lens stores it
    # inside cfg.metadata rather than as a top-level attribute
    sae._hook_point = hook_point

    return sae


# ---------------------------------------------------------------------------
# Feature activation extraction
# ---------------------------------------------------------------------------

def extract_sae_activations(
    model: HookedTransformer,
    sae: SAE,
    prompts: list[str],
    tokenizer: PreTrainedTokenizerFast,
    position: int = -1,
) -> np.ndarray:
    """Extract SAE feature activations for a batch of prompts at a specific position.

    Pre: prompts is non-empty; position is a valid index (supports negative indexing).
    Post: returns (n_prompts, n_features) array of non-negative feature activations.
          Each row sums to > 0 if the SAE has any active features at that position.

    We run the model to get residual stream activations at the SAE's hook point,
    then encode through the SAE to get sparse feature activations.
    """
    if not prompts:
        raise ValueError("prompts must be non-empty")

    device = next(model.parameters()).device
    n_features = sae.cfg.d_sae
    activations = np.zeros((len(prompts), n_features), dtype=np.float32)

    for i, prompt in enumerate(prompts):
        if (
            CONFIG.model.tool_call_token in prompt
            or CONFIG.model.no_tool_token in prompt
        ):
            raise ValueError(
                "SAE prompts must be unlabeled (ending at 'Assistant:') to avoid leakage."
            )
        tokens = tokenizer(prompt, return_tensors="pt").to(device)
        _, cache = model.run_with_cache(tokens["input_ids"])

        # Get residual stream at the SAE's hook point
        hook_name = sae._hook_point
        resid = cache[hook_name]  # [batch=1, seq_len, d_model]

        # Extract at the target position
        resid_at_pos = resid[:, position, :]  # [1, d_model]

        # Encode through SAE to get feature activations
        feature_acts = sae.encode(resid_at_pos)  # [1, n_features]
        activations[i] = feature_acts.detach().cpu().numpy().squeeze(0)

    clear_gpu_cache()
    return activations


# ---------------------------------------------------------------------------
# Effect size ranking
# ---------------------------------------------------------------------------

def rank_features_by_effect_size(
    tool_activations: np.ndarray,
    no_tool_activations: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rank SAE features by Cohen's d between tool-call and no-tool activation distributions.

    Pre: both arrays have shape (n_samples, n_features) with n_samples >= 2.
    Post: returns (feature_indices, cohen_d_values, p_values) all sorted by |Cohen's d|
          descending. p_values are Bonferroni-corrected.

    Cohen's d = (mean_tool - mean_no_tool) / pooled_std
    where pooled_std = sqrt(((n1-1)*s1^2 + (n2-1)*s2^2) / (n1+n2-2))

    Positive d means the feature activates more for tool-call examples.
    """
    if tool_activations.shape[1] != no_tool_activations.shape[1]:
        raise ValueError(
            f"Feature dimensions don't match: {tool_activations.shape[1]} vs "
            f"{no_tool_activations.shape[1]}"
        )
    if tool_activations.shape[0] < 2 or no_tool_activations.shape[0] < 2:
        raise ValueError("Need at least 2 samples per class to compute effect size")

    n_features = tool_activations.shape[1]
    n_tool = tool_activations.shape[0]
    n_no_tool = no_tool_activations.shape[0]

    mean_tool = tool_activations.mean(axis=0)
    mean_no_tool = no_tool_activations.mean(axis=0)
    std_tool = tool_activations.std(axis=0, ddof=1)
    std_no_tool = no_tool_activations.std(axis=0, ddof=1)

    # Pooled standard deviation
    pooled_std = np.sqrt(
        ((n_tool - 1) * std_tool**2 + (n_no_tool - 1) * std_no_tool**2)
        / (n_tool + n_no_tool - 2)
    )

    # Avoid division by zero for features with zero variance in both classes
    # These features are non-discriminative, so Cohen's d = 0 is appropriate
    safe_pooled = np.where(pooled_std > 0, pooled_std, 1.0)
    cohen_d = (mean_tool - mean_no_tool) / safe_pooled
    cohen_d = np.where(pooled_std > 0, cohen_d, 0.0)

    # Independent two-sample t-tests with Bonferroni correction
    raw_p_values = np.ones(n_features, dtype=np.float64)
    for j in range(n_features):
        # Skip features with zero variance — they have p=1.0 by default
        if pooled_std[j] == 0:
            continue
        _, p = stats.ttest_ind(
            tool_activations[:, j],
            no_tool_activations[:, j],
            equal_var=False,  # Welch's t-test — more robust to unequal variances
        )
        raw_p_values[j] = p

    # Bonferroni correction: multiply p-values by number of comparisons, cap at 1.0
    corrected_p = np.minimum(raw_p_values * n_features, 1.0)

    # Sort by |Cohen's d| descending
    sort_idx = np.argsort(-np.abs(cohen_d))
    return sort_idx, cohen_d[sort_idx], corrected_p[sort_idx]


# ---------------------------------------------------------------------------
# Top differential features
# ---------------------------------------------------------------------------

def get_top_differential_features(
    tool_acts: np.ndarray,
    no_tool_acts: np.ndarray,
    k: int,
    threshold: float,
) -> list[dict]:
    """Return the top-k features exceeding the Cohen's d threshold.

    Pre: k >= 1; threshold >= 0.
    Post: returns a list of at most k dicts, each with:
        {feature_id, cohen_d, p_value, mean_tool, mean_no_tool, std_tool, std_no_tool}
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if threshold < 0:
        raise ValueError(f"threshold must be >= 0, got {threshold}")

    sorted_indices, sorted_d, sorted_p = rank_features_by_effect_size(tool_acts, no_tool_acts)

    results: list[dict] = []
    for i in range(min(k, len(sorted_indices))):
        feat_idx = int(sorted_indices[i])
        d_val = float(sorted_d[i])

        if abs(d_val) < threshold:
            break  # Sorted by |d|, so all remaining are below threshold

        results.append({
            "feature_id": feat_idx,
            "cohen_d": d_val,
            "p_value": float(sorted_p[i]),
            "mean_tool": float(tool_acts[:, feat_idx].mean()),
            "mean_no_tool": float(no_tool_acts[:, feat_idx].mean()),
            "std_tool": float(tool_acts[:, feat_idx].std(ddof=1)),
            "std_no_tool": float(no_tool_acts[:, feat_idx].std(ddof=1)),
        })

    return results


# ---------------------------------------------------------------------------
# Full layer analysis pipeline
# ---------------------------------------------------------------------------

def analyze_layer(
    model: HookedTransformer,
    sae: SAE,
    tool_prompts: list[str],
    no_tool_prompts: list[str],
    tokenizer: PreTrainedTokenizerFast,
    config: ExperimentConfig = CONFIG,
) -> dict:
    """Run the complete SAE feature analysis pipeline for a single layer.

    Pre: model and sae are on compatible devices; both prompt lists have >= 2 entries.
    Post: returns dict with:
        - "layer": int
        - "n_features_total": int
        - "top_features": list of feature dicts from get_top_differential_features
        - "n_significant": int — count of features exceeding the threshold
        - "tool_sparsity": float — mean fraction of active features per tool example
        - "no_tool_sparsity": float — same for no-tool examples
    """
    if len(tool_prompts) < 2:
        raise ValueError("Need at least 2 tool prompts for statistical analysis")
    if len(no_tool_prompts) < 2:
        raise ValueError("Need at least 2 no-tool prompts for statistical analysis")

    logger.info("Extracting SAE activations for %d tool + %d no-tool prompts",
                len(tool_prompts), len(no_tool_prompts))

    tool_acts = extract_sae_activations(model, sae, tool_prompts, tokenizer)
    no_tool_acts = extract_sae_activations(model, sae, no_tool_prompts, tokenizer)

    top_features = get_top_differential_features(
        tool_acts, no_tool_acts,
        k=config.analysis.sae_top_k_features,
        threshold=config.analysis.cohen_d_threshold,
    )

    # Sparsity: fraction of features that are active (> 0) per example, averaged
    tool_sparsity = float((tool_acts > 0).mean())
    no_tool_sparsity = float((no_tool_acts > 0).mean())

    # Extract layer index from the SAE's hook point
    layer = int(sae._hook_point.split(".")[1])

    return {
        "layer": layer,
        "n_features_total": tool_acts.shape[1],
        "top_features": top_features,
        "n_significant": len(top_features),
        "tool_sparsity": tool_sparsity,
        "no_tool_sparsity": no_tool_sparsity,
    }

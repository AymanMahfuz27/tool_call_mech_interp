"""
Attention pattern extraction and analysis for key heads.

Architecture: Once activation patching identifies important heads, this module extracts
their attention patterns to understand *what* those heads attend to. For a "tool decision"
head, we might find it attends strongly to numbers (suggesting it detects computation needs)
or to the tool list (suggesting it checks tool availability).

We extract patterns for both tool-call and no-tool examples, then compare them to identify
what changes in the head's behavior between the two classes. The comparison uses mean
attention maps averaged over examples within each class — individual example patterns are
noisy, but class-level means reveal systematic differences.

Ownership: This module is called after activation_patching.py identifies target heads.
Results are used by visualization/attention_plots.py for pattern rendering and by
circuit_discovery.py for qualitative circuit description.
"""

from __future__ import annotations

import logging
import re
from typing import Sequence

import numpy as np
import torch
from jaxtyping import Float
from torch import Tensor
from transformer_lens import HookedTransformer
from transformers import PreTrainedTokenizerFast

from utils.memory_utils import clear_gpu_cache

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Token type classification
# ---------------------------------------------------------------------------

# Regex patterns for classifying individual tokens into semantic categories.
# These categories are tailored to our tool-calling domain where the key distinction
# is between "needs computation/lookup" tokens and "conceptual/definitional" tokens.
_TOKEN_TYPE_PATTERNS: dict[str, re.Pattern] = {
    "number": re.compile(r"^\d+\.?\d*$"),
    "operator": re.compile(r"^[+\-*/=%^]$"),
    "question_word": re.compile(r"^(?:what|how|when|where|who|why|which|is|are|do|does|can|could)$", re.IGNORECASE),
    "punctuation": re.compile(r"^[.,;:!?(){}[\]\"']$"),
}

# Tool names from our domain — matched as substrings since tokenization may split them
_TOOL_NAMES = {"calculator", "lookup", "datetime", "unit_conversion", "unit", "conversion"}


def _classify_token(token: str) -> str:
    """Classify a single token string into a semantic type.

    Post: returns one of "number", "operator", "question_word", "punctuation",
          "tool_name", or "other".
    """
    # Strip the leading space that GPT-2 tokenizer prepends to most tokens
    clean = token.strip().lstrip("Ġ")

    if not clean:
        return "other"

    for token_type, pattern in _TOKEN_TYPE_PATTERNS.items():
        if pattern.match(clean):
            return token_type

    if clean.lower() in _TOOL_NAMES:
        return "tool_name"

    return "other"


# ---------------------------------------------------------------------------
# Pattern extraction
# ---------------------------------------------------------------------------

def extract_attention_patterns(
    model: HookedTransformer,
    prompts: list[str],
    tokenizer: PreTrainedTokenizerFast,
    target_heads: list[tuple[int, int]],
) -> dict[tuple[int, int], np.ndarray]:
    """Extract attention patterns for specific heads across a set of prompts.

    Pre: target_heads is non-empty; each entry is (layer, head) with valid indices.
    Post: returns {(layer, head): np.ndarray of shape (n_prompts, seq_len, seq_len)}.
          Attention weights sum to 1.0 along the last axis (source positions).

    Note: prompts may have different token lengths. We pad all prompts to the max length
    in the batch and mask padding positions in the returned attention patterns (set to 0).
    """
    if not prompts:
        raise ValueError("prompts must be non-empty")
    if not target_heads:
        raise ValueError("target_heads must be non-empty")

    device = next(model.parameters()).device

    # Tokenize all prompts with padding to uniform length
    tokenized = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
    input_ids = tokenized["input_ids"]
    attention_mask = tokenized.get("attention_mask", None)

    n_prompts, seq_len = input_ids.shape

    # Run model once to cache all attention patterns
    _, cache = model.run_with_cache(input_ids)

    result: dict[tuple[int, int], np.ndarray] = {}

    for layer, head in target_heads:
        hook_name = f"blocks.{layer}.attn.hook_pattern"
        # Shape: [batch, n_heads, seq_len_q, seq_len_k]
        patterns = cache[hook_name][:, head, :, :].detach().cpu().numpy()

        # Zero out attention to padding positions so they don't distort analysis
        if attention_mask is not None:
            mask_np = attention_mask.cpu().numpy()  # [batch, seq_len]
            # Expand mask to [batch, 1, seq_len] for broadcasting over query positions
            key_mask = mask_np[:, np.newaxis, :]
            patterns = patterns * key_mask

        result[(layer, head)] = patterns

    clear_gpu_cache()
    return result


# ---------------------------------------------------------------------------
# Class-level comparison
# ---------------------------------------------------------------------------

def compute_attention_difference(
    tool_patterns: dict[tuple[int, int], np.ndarray],
    no_tool_patterns: dict[tuple[int, int], np.ndarray],
) -> dict[tuple[int, int], np.ndarray]:
    """Compute mean attention difference (tool - no_tool) for each head.

    Pre: both dicts have the same set of keys; arrays have compatible seq_len dimensions.
    Post: returns {(layer, head): diff_matrix} where diff_matrix has shape (seq_len, seq_len).
          Positive values = positions attended more in tool-call examples.
    """
    if set(tool_patterns.keys()) != set(no_tool_patterns.keys()):
        raise ValueError(
            "tool_patterns and no_tool_patterns must have the same head keys. "
            f"Got {set(tool_patterns.keys())} vs {set(no_tool_patterns.keys())}"
        )

    result: dict[tuple[int, int], np.ndarray] = {}

    for head_key in tool_patterns:
        tool_mean = tool_patterns[head_key].mean(axis=0)
        no_tool_mean = no_tool_patterns[head_key].mean(axis=0)

        # Handle different sequence lengths by truncating to the shorter one
        min_len = min(tool_mean.shape[0], no_tool_mean.shape[0])
        result[head_key] = tool_mean[:min_len, :min_len] - no_tool_mean[:min_len, :min_len]

    return result


# ---------------------------------------------------------------------------
# Token-type attention aggregation
# ---------------------------------------------------------------------------

def identify_attended_token_types(
    attention_pattern: np.ndarray,
    tokens: list[str],
) -> dict[str, float]:
    """Compute mean attention weight per token type for a single attention pattern.

    Pre: attention_pattern has shape (seq_len, seq_len); tokens has length seq_len.
    Post: returns {token_type: mean_attention_weight} where weights represent how much
          the final decision position (last token) attends to each token type on average.

    We focus on the last row of the attention pattern (the decision position's attention
    over all source positions) since that's where the tool-call decision happens.
    """
    if attention_pattern.shape[0] != len(tokens):
        raise ValueError(
            f"Pattern seq_len ({attention_pattern.shape[0]}) != token count ({len(tokens)})"
        )

    # Last row: what the decision position attends to
    decision_attention = attention_pattern[-1, :]

    # Group attention weights by token type
    type_weights: dict[str, list[float]] = {}
    for i, token in enumerate(tokens):
        token_type = _classify_token(token)
        type_weights.setdefault(token_type, []).append(float(decision_attention[i]))

    return {
        token_type: float(np.mean(weights))
        for token_type, weights in type_weights.items()
    }


# ---------------------------------------------------------------------------
# Head behavior summary
# ---------------------------------------------------------------------------

def summarize_head_behavior(
    model: HookedTransformer,
    tokenizer: PreTrainedTokenizerFast,
    head: tuple[int, int],
    tool_examples: list[str],
    no_tool_examples: list[str],
) -> dict:
    """Produce a high-level summary of what a head attends to differently between classes.

    Pre: head is a valid (layer, head_idx) pair; both example lists are non-empty.
    Post: returns dict with:
        - "head": (layer, head_idx)
        - "tool_type_attention": {type: mean_weight} for tool examples
        - "no_tool_type_attention": {type: mean_weight} for no-tool examples
        - "type_attention_diff": {type: tool_mean - no_tool_mean}
        - "most_increased_type": token type with largest positive diff
        - "most_decreased_type": token type with largest negative diff
    """
    if not tool_examples:
        raise ValueError("tool_examples must be non-empty")
    if not no_tool_examples:
        raise ValueError("no_tool_examples must be non-empty")

    layer, head_idx = head

    # Extract patterns for both classes
    tool_patterns = extract_attention_patterns(model, tool_examples, tokenizer, [head])
    no_tool_patterns = extract_attention_patterns(model, no_tool_examples, tokenizer, [head])

    # Compute per-token-type attention for each class
    tool_type_attn = _aggregate_type_attention(
        tool_patterns[head], tool_examples, tokenizer,
    )
    no_tool_type_attn = _aggregate_type_attention(
        no_tool_patterns[head], no_tool_examples, tokenizer,
    )

    # Compute difference across all types present in either class
    all_types = set(tool_type_attn.keys()) | set(no_tool_type_attn.keys())
    type_diff = {
        t: tool_type_attn.get(t, 0.0) - no_tool_type_attn.get(t, 0.0)
        for t in all_types
    }

    most_increased = max(type_diff, key=type_diff.get) if type_diff else "none"
    most_decreased = min(type_diff, key=type_diff.get) if type_diff else "none"

    return {
        "head": head,
        "tool_type_attention": tool_type_attn,
        "no_tool_type_attention": no_tool_type_attn,
        "type_attention_diff": type_diff,
        "most_increased_type": most_increased,
        "most_decreased_type": most_decreased,
    }


def _aggregate_type_attention(
    patterns: np.ndarray,
    prompts: list[str],
    tokenizer: PreTrainedTokenizerFast,
) -> dict[str, float]:
    """Average token-type attention across multiple examples.

    Handles variable-length tokenizations by computing per-example type weights
    then averaging across examples. This avoids bias toward longer sequences.
    """
    all_type_weights: dict[str, list[float]] = {}

    for i, prompt in enumerate(prompts):
        token_ids = tokenizer.encode(prompt)
        tokens = [tokenizer.decode([tid]) for tid in token_ids]
        seq_len = len(tokens)

        # Extract this example's pattern, truncated to its actual length
        pattern = patterns[i, :seq_len, :seq_len]
        type_weights = identify_attended_token_types(pattern, tokens)

        for token_type, weight in type_weights.items():
            all_type_weights.setdefault(token_type, []).append(weight)

    return {
        token_type: float(np.mean(weights))
        for token_type, weights in all_type_weights.items()
    }

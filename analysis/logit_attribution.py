"""
Direct Logit Attribution (DLA) for decomposing the tool-calling decision.

Architecture: DLA decomposes the final logit difference into additive contributions from
each component (attention heads, MLP layers, embeddings). Unlike activation patching which
measures causal importance, DLA measures each component's direct linear contribution to
the output logits via the unembedding matrix.

For each component c, its DLA score is:
    (output_c @ W_U[:, tool_token]) - (output_c @ W_U[:, no_tool_token])
where W_U is the unembedding matrix. This gives a complementary view to patching:
a head might have high DLA (directly writes tool-relevant info) but low patching importance
(because other heads can compensate), or vice versa.

The residual stream in a transformer is a sum of component outputs, and the final logits
are a linear function of the residual stream. This linearity makes the decomposition exact
— the sum of all component DLA scores equals the total logit difference (up to the bias term).

Ownership: Results feed into circuit_discovery.py alongside patching scores. The combined
ranking identifies heads that are both causally important AND directly contribute to the output.
"""

from __future__ import annotations

import logging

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
# Component output extraction
# ---------------------------------------------------------------------------

def _get_component_output(
    cache: dict,
    component_name: str,
    position: int,
) -> Float[Tensor, "d_model"]:
    """Extract a specific component's output vector at a given token position.

    Pre: component_name is a valid TransformerLens cache key;
         position is a valid index into the sequence dimension.
    Post: returns a 1D tensor of shape [d_model].

    TransformerLens cache keys follow patterns like:
      - "blocks.{L}.attn.hook_z" for attention head outputs (shape [batch, pos, head, d_head])
      - "blocks.{L}.hook_mlp_out" for MLP outputs (shape [batch, pos, d_model])
      - "hook_embed" for token embeddings (shape [batch, pos, d_model])
      - "hook_pos_embed" for positional embeddings (shape [batch, pos, d_model])
    """
    activation = cache[component_name]

    if activation.dim() == 4:
        # Attention result: [batch, pos, head, d_model] — caller must handle head dim
        raise ValueError(
            f"Component '{component_name}' has head dimension. "
            "Use _get_head_output() for per-head extraction."
        )

    # [batch, pos, d_model] -> [d_model] at the target position, averaged over batch
    return activation[:, position, :].mean(dim=0)


def _get_head_output(
    model: HookedTransformer,
    cache: dict,
    layer: int,
    head: int,
    position: int,
) -> Float[Tensor, "d_model"]:
    """Extract a single attention head's output at a given position, in d_model space.

    Pre: layer in [0, n_layers), head in [0, n_heads), position is valid.
    Post: returns a 1D tensor of shape [d_model].

    TransformerLens caches hook_z (pre-W_O, shape [batch, pos, head, d_head]) but not
    the per-head post-W_O result. We manually project through W_O[layer, head] to get
    the head's contribution in residual stream (d_model) space for DLA decomposition.
    """
    key = f"blocks.{layer}.attn.hook_z"
    # Shape: [batch, pos, n_heads, d_head]
    z = cache[key][:, position, head, :]  # [batch, d_head]

    # W_O[layer, head] has shape [d_head, d_model]
    W_O_head = model.W_O[layer, head]
    head_output = z @ W_O_head  # [batch, d_model]

    return head_output.mean(dim=0)


# ---------------------------------------------------------------------------
# Logit direction computation
# ---------------------------------------------------------------------------

def _get_logit_direction(
    model: HookedTransformer,
    tool_token_id: int,
    no_tool_token_id: int,
) -> Float[Tensor, "d_model"]:
    """Compute the "logit difference direction" in residual stream space.

    This is W_U[:, tool_token] - W_U[:, no_tool_token], the direction in d_model space
    that, when you dot-product with a component's output, gives that component's
    contribution to the logit difference.

    Post: returns a 1D tensor of shape [d_model] on the model's device.
    """
    W_U = model.W_U  # shape [d_model, vocab_size]
    return W_U[:, tool_token_id] - W_U[:, no_tool_token_id]


# ---------------------------------------------------------------------------
# Full DLA decomposition
# ---------------------------------------------------------------------------

def compute_dla(
    model: HookedTransformer,
    prompts: list[str],
    tokenizer: PreTrainedTokenizerFast,
    config: ExperimentConfig = CONFIG,
) -> dict:
    """Decompose the logit difference into per-component direct contributions.

    Pre: model is a HookedTransformer; prompts is non-empty; tokenizer has decision tokens.
    Post: returns dict with:
        - "head_dla": np.ndarray (n_layers, n_heads) — per-head DLA scores
        - "mlp_dla": np.ndarray (n_layers,) — per-MLP-layer DLA scores
        - "embed_dla": float — token + positional embedding contribution

    Each score represents how much that component directly pushes the logit difference
    in the tool_call direction (positive) or no_tool direction (negative).
    """
    if not prompts:
        raise ValueError("prompts must be non-empty")

    n_layers = config.model.n_layers
    n_heads = config.model.n_heads
    tool_token_id = tokenizer.convert_tokens_to_ids(config.model.tool_call_token)
    no_tool_token_id = tokenizer.convert_tokens_to_ids(config.model.no_tool_token)

    if tool_token_id == tokenizer.unk_token_id:
        raise ValueError(f"Tool call token '{config.model.tool_call_token}' not in tokenizer")
    if no_tool_token_id == tokenizer.unk_token_id:
        raise ValueError(f"No-tool token '{config.model.no_tool_token}' not in tokenizer")

    logit_dir = _get_logit_direction(model, tool_token_id, no_tool_token_id)

    # Accumulators
    head_dla = np.zeros((n_layers, n_heads), dtype=np.float64)
    mlp_dla = np.zeros(n_layers, dtype=np.float64)
    embed_dla = 0.0

    device = next(model.parameters()).device

    for prompt in prompts:
        if (
            config.model.tool_call_token in prompt
            or config.model.no_tool_token in prompt
        ):
            raise ValueError(
                "DLA prompts must be unlabeled (ending at 'Assistant:'). "
                "Found a prompt containing a decision token."
            )
        tokens = tokenizer(prompt, return_tensors="pt").to(device)
        _, cache = model.run_with_cache(tokens["input_ids"])

        # Decision position: last token
        seq_len = tokens["input_ids"].shape[1]
        pos = seq_len - 1

        # Per-head contributions
        for layer in range(n_layers):
            for head in range(n_heads):
                head_out = _get_head_output(model, cache, layer, head, pos)
                head_dla[layer, head] += head_out @ logit_dir

            # MLP contribution
            mlp_out = _get_component_output(cache, f"blocks.{layer}.hook_mlp_out", pos)
            mlp_dla[layer] += mlp_out @ logit_dir

        # Embedding contribution (token + positional)
        token_embed = _get_component_output(cache, "hook_embed", pos)
        pos_embed = _get_component_output(cache, "hook_pos_embed", pos)
        embed_dla += ((token_embed + pos_embed) @ logit_dir).item()

        clear_gpu_cache()

    # Average across prompts
    n = len(prompts)
    head_dla /= n
    mlp_dla /= n
    embed_dla /= n

    return {
        "head_dla": head_dla,
        "mlp_dla": mlp_dla,
        "embed_dla": embed_dla,
    }


# ---------------------------------------------------------------------------
# Single-example decomposition (for detailed case studies)
# ---------------------------------------------------------------------------

def decompose_single_example(
    model: HookedTransformer,
    prompt: str,
    tokenizer: PreTrainedTokenizerFast,
    config: ExperimentConfig = CONFIG,
) -> dict:
    """Full DLA decomposition for a single example, with all component scores.

    Pre: prompt is a non-empty string; model and tokenizer are properly configured.
    Post: returns dict with same structure as compute_dla plus:
        - "total_logit_diff": float — the actual logit difference from the full model
        - "reconstruction_error": float — |total - sum_of_components|, should be near zero

    The reconstruction error serves as a sanity check: since the residual stream is a
    linear sum of components, the DLA decomposition should reconstruct the total exactly
    (up to the bias term from LayerNorm / unembedding bias).
    """
    if not prompt:
        raise ValueError("prompt must be non-empty")
    if (
        config.model.tool_call_token in prompt
        or config.model.no_tool_token in prompt
    ):
        raise ValueError(
            "Prompt must be unlabeled (ending at 'Assistant:') for DLA decomposition."
        )

    result = compute_dla(model, [prompt], tokenizer, config)

    # Compute actual total logit diff for sanity check
    device = next(model.parameters()).device
    tokens = tokenizer(prompt, return_tensors="pt").to(device)
    logits = model(tokens["input_ids"])

    tool_token_id = tokenizer.convert_tokens_to_ids(config.model.tool_call_token)
    no_tool_token_id = tokenizer.convert_tokens_to_ids(config.model.no_tool_token)

    last_logits = logits[:, -1, :]
    total_diff = (last_logits[:, tool_token_id] - last_logits[:, no_tool_token_id]).mean().item()

    component_sum = (
        result["head_dla"].sum()
        + result["mlp_dla"].sum()
        + result["embed_dla"]
    )

    result["total_logit_diff"] = total_diff
    result["reconstruction_error"] = abs(total_diff - component_sum)

    return result

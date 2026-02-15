"""
Activation patching to identify causally important attention heads for tool-calling.

Architecture: We use the "patching" technique from Meng et al. (2022) / Wang et al. (2022)
adapted for our tool-calling setting. For each of 144 (layer, head) pairs:
  1. Run the model on a "tool-needed" prompt -> get clean activations
  2. Run the model on a matched "no-tool" prompt -> get corrupted activations
  3. Re-run the clean prompt but patch in the corrupted head's output at (layer, head)
  4. Measure how much the <|tool_call|> logit drops

A large drop means that head is important for the tool-calling decision. The result is a
12x12 importance matrix that reveals the "tool decision circuit."

Implementation uses TransformerLens hooks for clean activation access. We patch at the
attention output (z) level, which is the standard granularity for head-level attribution.

Ownership: Called by the main experiment runner after fine-tuning. Results feed into
circuit_discovery.py for circuit synthesis and visualization/heatmaps.py for plotting.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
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
# Minimal pair data structure
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PatchingPair:
    """A matched pair of prompts that differ only in whether a tool is needed.

    tool_prompt:   requires computation / lookup (model should output <|tool_call|>).
    no_tool_prompt: conceptual / definitional (model should output <|no_tool|>).
    """
    tool_prompt: str
    no_tool_prompt: str


# ---------------------------------------------------------------------------
# Pair generation
# ---------------------------------------------------------------------------

# Structured templates that create minimal pairs with matched surface structure.
# Each tuple: (tool_prompt_template, no_tool_prompt_template).
_PAIR_TEMPLATES: list[tuple[str, str]] = [
    ("What is {a} * {b}?", "What does multiplication mean?"),
    ("Calculate {a} + {b}.", "Explain what addition is."),
    ("What is {a} / {b}?", "Define the term 'quotient'."),
    ("What is {a} - {b}?", "What is the concept of subtraction?"),
    ("Compute {a} squared.", "What does squaring a number mean?"),
    ("What is the square root of {a}?", "Explain what a square root represents conceptually."),
    ("Convert {a} miles to kilometers.", "What is a kilometer?"),
    ("Convert {a} pounds to kilograms.", "Explain the difference between mass and weight."),
    ("What is {a} Fahrenheit in Celsius?", "Why do some countries use Fahrenheit and others Celsius?"),
    ("What day of the week is January {day}, 2025?", "How many days are in a week?"),
    ("How many days between March 1 and April {day}?", "What is the Gregorian calendar?"),
    ("What is the current stock price of AAPL?", "What company does the ticker AAPL represent?"),
    ("What is the weather in London right now?", "In what country is London located?"),
    ("Look up today's closing price for GOOGL.", "What stock exchange is GOOGL listed on?"),
    ("What is {a} percent of {b}?", "What does 'percentage' mean in mathematics?"),
    ("What is {a} mod {b}?", "What does 'modulo' mean in arithmetic?"),
    ("Calculate {a} factorial.", "Explain what a factorial represents."),
    ("Is 2024 a leap year?", "What is a leap year?"),
    ("What is the current Bitcoin price?", "Explain what cryptocurrency is."),
    ("Convert {a} gallons to liters.", "What is the difference between volume and capacity?"),
]

TOOLS_LIST = "[calculator, lookup, datetime, unit_conversion]"


def generate_patching_pairs(
    n: int,
    seed: int = CONFIG.data.seed,
) -> list[PatchingPair]:
    """Generate n minimal pairs for activation patching.

    Pre: n >= 1.
    Post: returned list has exactly n PatchingPairs, each with formatted tool/no-tool prompts
          wrapped in the standard "User: ... Available tools: ... Assistant:" template.
    """
    if n < 1:
        raise ValueError(f"Need at least 1 patching pair, got {n}")

    import random
    rng = random.Random(seed)

    pairs: list[PatchingPair] = []
    for i in range(n):
        template_tool, template_no_tool = _PAIR_TEMPLATES[i % len(_PAIR_TEMPLATES)]

        a = rng.randint(10, 999)
        b = rng.randint(2, 999)
        day = rng.randint(1, 28)

        tool_q = template_tool.format(a=a, b=b, day=day)
        no_tool_q = template_no_tool.format(a=a, b=b, day=day)

        tool_prompt = f"User: {tool_q}\nAvailable tools: {TOOLS_LIST}\nAssistant:"
        no_tool_prompt = f"User: {no_tool_q}\nAvailable tools: {TOOLS_LIST}\nAssistant:"

        pairs.append(PatchingPair(tool_prompt=tool_prompt, no_tool_prompt=no_tool_prompt))

    return pairs


# ---------------------------------------------------------------------------
# Hook construction
# ---------------------------------------------------------------------------

def _make_patching_hook(
    corrupted_cache: dict,
    layer: int,
    head: int,
    hook_name: str,
) -> Callable:
    """Return a hook that patches in corrupted activations for a specific head.

    The hook replaces the attention output (z) at (layer, head) with the corresponding
    value from the corrupted run. TransformerLens z tensors have shape
    [batch, pos, head_index, d_head], so we slice on dim=2.
    """
    corrupted_z = corrupted_cache[hook_name]

    def hook_fn(
        activation: Float[Tensor, "batch pos head d_head"],
        hook,
    ) -> Float[Tensor, "batch pos head d_head"]:
        # Patch up to the shorter sequence length — tool and no-tool prompts
        # may tokenize to different lengths
        min_pos = min(activation.shape[1], corrupted_z.shape[1])
        activation[:, :min_pos, head, :] = corrupted_z[:, :min_pos, head, :]
        return activation

    return hook_fn


# ---------------------------------------------------------------------------
# Logit difference computation
# ---------------------------------------------------------------------------

def _compute_logit_diff(
    logits: Float[Tensor, "batch pos vocab"],
    tool_token_id: int,
    no_tool_token_id: int,
) -> float:
    """Extract logit difference (tool - no_tool) at the last token position.

    Pre: logits has shape [batch, seq_len, vocab_size]; token IDs are valid indices.
    Post: returns a scalar float — positive means model favors tool_call.
    """
    # Last position logits: shape [batch, vocab]
    last_logits = logits[:, -1, :]
    tool_logit = last_logits[:, tool_token_id].mean().item()
    no_tool_logit = last_logits[:, no_tool_token_id].mean().item()
    return tool_logit - no_tool_logit


# ---------------------------------------------------------------------------
# Main patching loop
# ---------------------------------------------------------------------------

def run_activation_patching(
    model: HookedTransformer,
    pairs: list[PatchingPair],
    tokenizer: PreTrainedTokenizerFast,
    config: ExperimentConfig = CONFIG,
) -> np.ndarray:
    """Run activation patching across all (layer, head) pairs.

    Pre: model is a HookedTransformer wrapping the fine-tuned GPT-2 Small;
         pairs is non-empty; tokenizer has <|tool_call|> and <|no_tool|> tokens.
    Post: returns a (n_layers, n_heads) numpy array where entry [l, h] is the mean
          logit diff change when head (l, h) is patched with corrupted activations.
          Higher values = more important head.

    Process: For each pair, we measure the "clean" logit diff, then for each head we
    patch in the corrupted head output and measure the "patched" logit diff. The
    importance score is (clean_diff - patched_diff), i.e., how much the tool-call
    advantage drops when this head is corrupted.
    """
    if not pairs:
        raise ValueError("pairs must be non-empty")

    n_layers = config.model.n_layers
    n_heads = config.model.n_heads

    tool_token_id = tokenizer.convert_tokens_to_ids(config.model.tool_call_token)
    no_tool_token_id = tokenizer.convert_tokens_to_ids(config.model.no_tool_token)

    if tool_token_id == tokenizer.unk_token_id:
        raise ValueError(f"Tool call token '{config.model.tool_call_token}' not in tokenizer")
    if no_tool_token_id == tokenizer.unk_token_id:
        raise ValueError(f"No-tool token '{config.model.no_tool_token}' not in tokenizer")

    # Accumulator: importance[layer, head] = sum of logit diff drops across pairs
    importance = np.zeros((n_layers, n_heads), dtype=np.float64)
    batch_size = config.analysis.patching_batch_size

    for batch_start in range(0, len(pairs), batch_size):
        batch_pairs = pairs[batch_start:batch_start + batch_size]
        logger.info(
            "Patching batch %d-%d / %d",
            batch_start, batch_start + len(batch_pairs), len(pairs),
        )

        for pair in batch_pairs:
            importance += _patch_single_pair(
                model, pair, tokenizer, tool_token_id, no_tool_token_id,
                n_layers, n_heads,
            )

        clear_gpu_cache()

    # Average across all pairs
    importance /= len(pairs)
    return importance


def _patch_single_pair(
    model: HookedTransformer,
    pair: PatchingPair,
    tokenizer: PreTrainedTokenizerFast,
    tool_token_id: int,
    no_tool_token_id: int,
    n_layers: int,
    n_heads: int,
) -> np.ndarray:
    """Compute importance scores for all (layer, head) from a single minimal pair.

    Returns a (n_layers, n_heads) array of logit-diff drops for this pair.
    """
    device = next(model.parameters()).device

    # Tokenize both prompts
    tool_tokens = tokenizer(pair.tool_prompt, return_tensors="pt", padding=True).to(device)
    no_tool_tokens = tokenizer(pair.no_tool_prompt, return_tensors="pt", padding=True).to(device)

    # 1. Clean run: get baseline logit diff on the tool prompt
    clean_logits, clean_cache = model.run_with_cache(tool_tokens["input_ids"])
    clean_diff = _compute_logit_diff(clean_logits, tool_token_id, no_tool_token_id)

    # 2. Corrupted run: cache activations from the no-tool prompt
    _, corrupted_cache = model.run_with_cache(no_tool_tokens["input_ids"])

    # 3. For each (layer, head), patch corrupted z into the clean run
    pair_importance = np.zeros((n_layers, n_heads), dtype=np.float64)

    for layer in range(n_layers):
        hook_name = f"blocks.{layer}.attn.hook_z"

        for head in range(n_heads):
            hook_fn = _make_patching_hook(corrupted_cache, layer, head, hook_name)

            patched_logits = model.run_with_hooks(
                tool_tokens["input_ids"],
                fwd_hooks=[(hook_name, hook_fn)],
            )
            patched_diff = _compute_logit_diff(patched_logits, tool_token_id, no_tool_token_id)

            # Importance = how much the tool-call advantage dropped
            pair_importance[layer, head] = clean_diff - patched_diff

    return pair_importance

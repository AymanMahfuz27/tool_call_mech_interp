"""
Token utilities for the tool-calling decision boundary.

Architecture: We extend GPT-2's tokenizer with two special tokens that mark the binary
decision point — <|tool_call|> and <|no_tool|>. The model's logit difference at the
position where these tokens appear is the primary signal for all interpretability analysis.

Mean-initialization: New token embeddings are initialized to the mean of existing embeddings
rather than random, preventing gradient explosion in early training steps.
"""

import torch
from transformers import AutoTokenizer, PreTrainedTokenizerFast, PreTrainedModel

from configs.experiment_config import CONFIG


def setup_tokenizer(
    model_name: str = CONFIG.model.model_name,
    local_files_only: bool = True,
) -> PreTrainedTokenizerFast:
    """Load a GPT-2 tokenizer and add special decision tokens.

    Pre: model_name is a valid HuggingFace model identifier.
    Post: returned tokenizer has <|tool_call|> and <|no_tool|> in its vocabulary,
          and pad_token is set to eos_token (GPT-2 has no native pad token).
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        local_files_only=local_files_only,
    )

    # GPT-2 lacks a pad token — reuse eos so padding doesn't introduce unknown IDs
    tokenizer.pad_token = tokenizer.eos_token

    special_tokens = {
        "additional_special_tokens": [
            CONFIG.model.tool_call_token,
            CONFIG.model.no_tool_token,
        ]
    }
    n_added = tokenizer.add_special_tokens(special_tokens)
    if n_added == 0:
        raise RuntimeError(
            f"Expected to add 2 special tokens but added {n_added}. "
            "Tokens may already exist in the vocabulary."
        )

    return tokenizer


def extend_model_embeddings(model: PreTrainedModel, tokenizer: PreTrainedTokenizerFast) -> None:
    """Resize model embeddings to fit new tokens, then mean-initialize the new rows.

    Mean-initialization sets each new embedding vector to the mean of all original
    embeddings. This keeps the new tokens in the same region of embedding space as
    existing tokens, avoiding gradient spikes that random init would cause.

    Pre: tokenizer vocab size > model embedding size (i.e., special tokens were added).
    Post: model.get_input_embeddings() has shape [len(tokenizer), d_model] and new rows
          are set to the mean of the original embedding matrix.
    """
    original_vocab_size = model.get_input_embeddings().weight.shape[0]
    new_vocab_size = len(tokenizer)

    if new_vocab_size <= original_vocab_size:
        raise ValueError(
            f"Tokenizer vocab ({new_vocab_size}) is not larger than model vocab "
            f"({original_vocab_size}). Did you forget to call setup_tokenizer first?"
        )

    model.resize_token_embeddings(new_vocab_size)

    # Mean-initialize the new embedding rows
    with torch.no_grad():
        embeddings = model.get_input_embeddings().weight
        original_mean = embeddings[:original_vocab_size].mean(dim=0)
        embeddings[original_vocab_size:] = original_mean


def get_decision_token_ids(tokenizer: PreTrainedTokenizerFast) -> dict[str, int]:
    """Return a mapping from special token name to its integer ID.

    Pre: tokenizer contains both <|tool_call|> and <|no_tool|>.
    Post: returned dict has exactly two entries with valid (non-None) integer IDs.
    """
    tool_call_id = tokenizer.convert_tokens_to_ids(CONFIG.model.tool_call_token)
    no_tool_id = tokenizer.convert_tokens_to_ids(CONFIG.model.no_tool_token)

    # convert_tokens_to_ids returns the unk_token_id if the token isn't found
    unk_id = tokenizer.unk_token_id
    if tool_call_id == unk_id or no_tool_id == unk_id:
        raise ValueError(
            "Special tokens not found in tokenizer vocabulary. "
            "Call setup_tokenizer() before get_decision_token_ids()."
        )

    return {
        CONFIG.model.tool_call_token: tool_call_id,
        CONFIG.model.no_tool_token: no_tool_id,
    }

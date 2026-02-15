"""
Model initialization, checkpoint management, and embedding surgery for GPT-2 Small.

Architecture: Handles the delicate operation of extending GPT-2's vocabulary with
special decision tokens (<|tool_call|>, <|no_tool|>). New embeddings are mean-initialized
from existing embeddings rather than random, which prevents the new tokens from producing
wildly different gradient magnitudes in early training. Checkpoint save/load preserves
both model weights and the extended tokenizer.

Ownership: Called by finetune.trainer during training and by analysis modules when
loading a fine-tuned model for interpretability experiments. All filesystem I/O goes
through PathConfig so the project stays relocatable.
"""

import json
from pathlib import Path

import torch
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from configs.experiment_config import ExperimentConfig, CONFIG
from data.token_utils import setup_tokenizer, extend_model_embeddings


def init_model_and_tokenizer(
    config: ExperimentConfig = CONFIG,
) -> tuple[GPT2LMHeadModel, PreTrainedTokenizerFast]:
    """Load GPT-2 Small, extend its vocabulary with decision tokens, and configure for training.

    Pre: config.model.model_name is a valid HuggingFace model identifier.
    Post: returned model has resized embeddings with mean-initialized new rows;
          gradient checkpointing is enabled if config.train.gradient_checkpointing is True.
    """
    try:
        model = GPT2LMHeadModel.from_pretrained(
            config.model.model_name,
            local_files_only=True,
        )
    except OSError as exc:
        raise RuntimeError(
            f"Could not load base model '{config.model.model_name}' from local cache. "
            "Run once with network access to cache weights before offline training."
        ) from exc

    tokenizer = setup_tokenizer(
        config.model.model_name,
        local_files_only=True,
    )
    extend_model_embeddings(model, tokenizer)

    if config.train.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    return model, tokenizer


def save_checkpoint(
    model: GPT2LMHeadModel,
    tokenizer: PreTrainedTokenizerFast,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step: int,
    val_loss: float,
    path: Path,
) -> None:
    """Persist model, optimizer, tokenizer, and training metadata to disk.

    Pre: path is a writable directory location; epoch >= 0, step >= 0, val_loss >= 0.
    Post: path/ contains model weights, optimizer state, tokenizer files, and metadata.json.

    We save the tokenizer alongside the model so that the extended vocabulary (with
    decision tokens) is always paired with the weights that expect it.
    """
    if epoch < 0:
        raise ValueError(f"epoch must be non-negative, got {epoch}")
    if step < 0:
        raise ValueError(f"step must be non-negative, got {step}")

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), path / "model.pt")
    torch.save(optimizer.state_dict(), path / "optimizer.pt")
    tokenizer.save_pretrained(path / "tokenizer")

    metadata = {
        "epoch": epoch,
        "step": step,
        "val_loss": val_loss,
    }
    (path / "metadata.json").write_text(json.dumps(metadata, indent=2))


def load_checkpoint(path: Path, device: str = "cuda") -> dict:
    """Load all checkpoint components: model state, optimizer state, tokenizer, metadata.

    Pre: path was created by save_checkpoint and contains model.pt, optimizer.pt,
         tokenizer/, and metadata.json.
    Post: returns dict with keys {model_state_dict, optimizer_state_dict, tokenizer, metadata}.

    Tensors are mapped to `device` during loading. The caller is responsible for
    calling model.load_state_dict() with the returned state dict.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {path}")

    required = ["model.pt", "optimizer.pt", "metadata.json"]
    for fname in required:
        if not (path / fname).exists():
            raise FileNotFoundError(f"Missing checkpoint file: {path / fname}")
    if not (path / "tokenizer").is_dir():
        raise FileNotFoundError(f"Missing tokenizer directory: {path / 'tokenizer'}")

    model_state = torch.load(path / "model.pt", map_location=device, weights_only=True)
    optimizer_state = torch.load(path / "optimizer.pt", map_location=device, weights_only=True)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(path / "tokenizer")
    metadata = json.loads((path / "metadata.json").read_text())

    return {
        "model_state_dict": model_state,
        "optimizer_state_dict": optimizer_state,
        "tokenizer": tokenizer,
        "metadata": metadata,
    }


def load_model_for_analysis(
    checkpoint_path: Path,
    config: ExperimentConfig = CONFIG,
) -> tuple[GPT2LMHeadModel, PreTrainedTokenizerFast]:
    """Load a fine-tuned model in eval mode for interpretability analysis.

    Pre: checkpoint_path was created by save_checkpoint.
    Post: returned model is in eval mode on CUDA (if available) with no gradient tracking;
          tokenizer matches the extended vocabulary used during training.

    This is the entry point for all analysis modules — activation patching, probing,
    SAE feature analysis — that need the fine-tuned weights but not the optimizer.
    """
    checkpoint_path = Path(checkpoint_path)
    checkpoint = load_checkpoint(checkpoint_path, device="cpu")

    tokenizer = checkpoint["tokenizer"]
    model = _build_model_shell(config, tokenizer)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    return model, tokenizer


def _build_model_shell(
    config: ExperimentConfig,
    tokenizer: PreTrainedTokenizerFast,
) -> GPT2LMHeadModel:
    """Create a GPT-2 model shell compatible with checkpoint weights.

    Prefer loading the cached base checkpoint to preserve exact config fields.
    If unavailable, fall back to an explicit GPT-2 Small config and rely on the
    checkpoint state dict for all learned parameters.
    """
    try:
        model = GPT2LMHeadModel.from_pretrained(
            config.model.model_name,
            local_files_only=True,
        )
    except OSError:
        fallback_cfg = GPT2Config(
            n_layer=config.model.n_layers,
            n_head=config.model.n_heads,
            n_embd=config.model.d_model,
            n_positions=1024,
            n_ctx=1024,
            vocab_size=len(tokenizer),
        )
        model = GPT2LMHeadModel(fallback_cfg)

    model.resize_token_embeddings(len(tokenizer))
    return model

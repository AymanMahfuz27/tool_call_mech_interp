"""
VRAM and system memory monitoring for RTX 3060 12GB constraint management.

Architecture: Provides decorators and context managers for tracking peak GPU memory
during critical operations (fine-tuning batches, activation patching). Logs warnings
when VRAM usage exceeds configurable thresholds, allowing early detection of OOM risks
before they crash long-running experiments.

Design decisions:
- All functions gracefully degrade when CUDA is unavailable (return zeros, log once)
  so the rest of the pipeline can run on CPU for debugging without code changes.
- The @memory_tracked decorator resets PyTorch's peak-memory counter around the
  decorated call, giving per-operation peak measurements rather than cumulative ones.
- estimate_activation_memory uses a simple analytical formula (not profiling) so it
  can be called at planning time before any GPU allocation happens.
"""

import functools
import gc
import logging
from typing import Optional

import torch

# Detect CUDA once at import time to avoid repeated checks
CUDA_AVAILABLE = torch.cuda.is_available()

# Default warning threshold in GB — tuned for RTX 3060 12GB leaving ~2GB headroom
_DEFAULT_WARN_THRESHOLD_GB = 10.0


def get_gpu_memory_stats() -> dict:
    """Return current GPU memory usage as a dict with keys in GB.

    Post: returns dict with keys {allocated_gb, reserved_gb, max_allocated_gb, free_gb}.
          All values are floats >= 0. Returns zeros if CUDA is unavailable.
    """
    if not CUDA_AVAILABLE:
        return {
            "allocated_gb": 0.0,
            "reserved_gb": 0.0,
            "max_allocated_gb": 0.0,
            "free_gb": 0.0,
        }

    allocated = torch.cuda.memory_allocated() / (1024 ** 3)
    reserved = torch.cuda.memory_reserved() / (1024 ** 3)
    max_allocated = torch.cuda.max_memory_allocated() / (1024 ** 3)

    # Total device memory minus what PyTorch has reserved
    total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    free = total - reserved

    return {
        "allocated_gb": round(allocated, 3),
        "reserved_gb": round(reserved, 3),
        "max_allocated_gb": round(max_allocated, 3),
        "free_gb": round(free, 3),
    }


def log_memory(logger: logging.Logger, tag: str) -> None:
    """Log current GPU memory stats with a descriptive tag.

    Pre: `tag` is non-empty.
    Post: one INFO-level log line emitted with memory stats, or a DEBUG note if no GPU.
    """
    if not tag:
        raise ValueError("tag must be non-empty")

    if not CUDA_AVAILABLE:
        logger.debug("log_memory(%s): CUDA not available, skipping", tag)
        return

    stats = get_gpu_memory_stats()
    logger.info(
        "[%s] GPU mem: alloc=%.2fGB  reserved=%.2fGB  peak=%.2fGB  free=%.2fGB",
        tag,
        stats["allocated_gb"],
        stats["reserved_gb"],
        stats["max_allocated_gb"],
        stats["free_gb"],
    )


def clear_gpu_cache() -> None:
    """Release cached GPU memory and run Python garbage collection.

    Safe to call when CUDA is unavailable (gc.collect still runs).
    """
    gc.collect()
    if CUDA_AVAILABLE:
        torch.cuda.empty_cache()


def memory_tracked(
    tag: str,
    warn_threshold_gb: float = _DEFAULT_WARN_THRESHOLD_GB,
    logger: Optional[logging.Logger] = None,
):
    """Decorator that logs GPU memory before/after and warns if peak exceeds threshold.

    Pre: `tag` is non-empty, `warn_threshold_gb` > 0.

    Usage:
        @memory_tracked("forward_pass", warn_threshold_gb=9.5)
        def run_batch(batch):
            ...

    The decorator resets PyTorch's peak-memory counter before the call so the
    reported peak is scoped to this specific operation, not cumulative.
    """
    if not tag:
        raise ValueError("tag must be non-empty")
    if warn_threshold_gb <= 0:
        raise ValueError(f"warn_threshold_gb must be positive, got {warn_threshold_gb}")

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            _logger = logger or logging.getLogger(fn.__module__)

            if CUDA_AVAILABLE:
                torch.cuda.reset_peak_memory_stats()

            log_memory(_logger, f"{tag}:before")

            result = fn(*args, **kwargs)

            stats_after = get_gpu_memory_stats()
            log_memory(_logger, f"{tag}:after")

            peak = stats_after["max_allocated_gb"]
            if CUDA_AVAILABLE and peak > warn_threshold_gb:
                _logger.warning(
                    "[%s] Peak VRAM %.2fGB exceeds threshold %.2fGB — OOM risk",
                    tag, peak, warn_threshold_gb,
                )

            return result
        return wrapper
    return decorator


def estimate_activation_memory(
    n_layers: int,
    seq_len: int,
    batch_size: int,
    d_model: int,
) -> float:
    """Rough GB estimate for storing all intermediate activations across layers.

    Pre: all arguments must be positive integers.
    Post: returns a float > 0 representing estimated GB.

    Formula: each layer stores one activation tensor of shape (batch, seq, d_model)
    in float32 (4 bytes). This is a lower bound — real usage includes attention maps,
    MLP intermediates, and gradient buffers, so multiply by ~3-4x for fine-tuning.
    For inference-only activation caching (patching), the raw estimate is closer.

    Useful for deciding batch sizes before committing GPU memory:
        est = estimate_activation_memory(n_layers=12, seq_len=512, batch_size=8, d_model=768)
        if est > 8.0:
            batch_size = batch_size // 2
    """
    if n_layers <= 0:
        raise ValueError(f"n_layers must be positive, got {n_layers}")
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if d_model <= 0:
        raise ValueError(f"d_model must be positive, got {d_model}")

    bytes_per_element = 4  # float32
    elements_per_layer = batch_size * seq_len * d_model
    total_bytes = n_layers * elements_per_layer * bytes_per_element
    return total_bytes / (1024 ** 3)

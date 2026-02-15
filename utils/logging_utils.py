"""
Structured logging for experiment tracking.

Architecture: Thin wrapper around Python's logging module that provides structured
JSON-line logging to files alongside human-readable console output. Each experiment
phase gets its own log file, and all entries include timestamps and phase tags for
easy filtering during analysis.

The dual-handler approach lets us tail console output during runs while retaining
machine-parseable JSON logs for post-hoc analysis (e.g. plotting loss curves,
comparing patching effects across layers). JSON-lines format chosen over CSV because
the metrics dict varies across phases (fine-tuning vs activation patching vs probing).
"""

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path


class _JsonLineFormatter(logging.Formatter):
    """Formats log records as single-line JSON objects.

    Only activates for records that carry structured `_json_payload` data;
    falls back to plain text for standard log messages so the file handler
    can serve double duty without corrupting the JSON-lines stream.
    """

    def format(self, record: logging.LogRecord) -> str:
        payload = getattr(record, "_json_payload", None)
        if payload is not None:
            return json.dumps(payload, default=str)
        # Non-structured messages: wrap in minimal JSON envelope
        return json.dumps({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "message": record.getMessage(),
        }, default=str)


def setup_logger(
    name: str,
    log_dir: Path,
    level: int = logging.INFO,
) -> logging.Logger:
    """Create a logger with console (human-readable) and file (JSON-lines) handlers.

    Pre: `name` is non-empty; `log_dir` is a writable directory path.
    Post: returned logger has exactly two handlers (console + file) and writes
          JSON-lines to `<log_dir>/<name>.jsonl`.
    """
    if not name:
        raise ValueError("Logger name must be non-empty")

    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Prevent duplicate handlers if setup_logger is called twice with same name
    if logger.handlers:
        return logger

    # Console: human-readable
    console = logging.StreamHandler()
    console.setLevel(level)
    console.setFormatter(logging.Formatter(
        "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    ))
    logger.addHandler(console)

    # File: JSON-lines for machine parsing
    file_handler = logging.FileHandler(log_dir / f"{name}.jsonl")
    file_handler.setLevel(level)
    file_handler.setFormatter(_JsonLineFormatter())
    logger.addHandler(file_handler)

    return logger


def log_metrics(
    logger: logging.Logger,
    phase: str,
    step: int,
    metrics: dict,
) -> None:
    """Log a metrics dictionary with phase/step context.

    Pre: `phase` is non-empty, `step` >= 0, `metrics` is a non-empty dict.
    Post: one JSON-lines entry written with keys {timestamp, phase, step, metrics}.

    The human-readable console line shows a compact summary; the JSON handler
    captures the full metrics dict for downstream analysis.
    """
    if not phase:
        raise ValueError("phase must be non-empty")
    if step < 0:
        raise ValueError(f"step must be non-negative, got {step}")
    if not metrics:
        raise ValueError("metrics dict must be non-empty")

    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "phase": phase,
        "step": step,
        "metrics": metrics,
    }

    # Compact console summary: "train | step=100 | loss=0.432 acc=0.91"
    flat = " ".join(f"{k}={v}" for k, v in metrics.items())
    record = logger.makeRecord(
        logger.name, logging.INFO, "", 0,
        f"{phase} | step={step} | {flat}",
        args=None, exc_info=None,
    )
    record._json_payload = payload
    logger.handle(record)


def log_phase_start(logger: logging.Logger, phase: str) -> None:
    """Mark the beginning of an experiment phase (e.g. 'fine_tuning', 'patching').

    Pre: `phase` is non-empty.
    Post: emits a structured log entry with event='phase_start'.
    """
    if not phase:
        raise ValueError("phase must be non-empty")

    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "phase": phase,
        "event": "phase_start",
    }
    record = logger.makeRecord(
        logger.name, logging.INFO, "", 0,
        f"=== Phase START: {phase} ===",
        args=None, exc_info=None,
    )
    record._json_payload = payload
    logger.handle(record)


def log_phase_end(
    logger: logging.Logger,
    phase: str,
    summary: dict,
) -> None:
    """Mark the end of an experiment phase with a summary dict.

    Pre: `phase` is non-empty, `summary` is a dict (may be empty for phases
         that only signal completion).
    Post: emits a structured log entry with event='phase_end' and the summary.
    """
    if not phase:
        raise ValueError("phase must be non-empty")

    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "phase": phase,
        "event": "phase_end",
        "summary": summary,
    }
    flat = " ".join(f"{k}={v}" for k, v in summary.items()) if summary else "(no summary)"
    record = logger.makeRecord(
        logger.name, logging.INFO, "", 0,
        f"=== Phase END: {phase} | {flat} ===",
        args=None, exc_info=None,
    )
    record._json_payload = payload
    logger.handle(record)

"""
Centralized experiment configuration for the tool-calling mechanistic interpretability project.

Architecture: Single dataclass holds all hyperparameters, paths, and seeds. Every module imports
from here rather than defining its own constants. This ensures reproducibility and makes
hyperparameter sweeps trivial.
"""

from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class DataConfig:
    """Controls synthetic dataset generation and loading."""
    n_examples: int = 10_000
    train_ratio: float = 0.80
    val_ratio: float = 0.10
    test_ratio: float = 0.10
    max_seq_len: int = 256  # GPT-2 context is 1024; 256 is plenty for our short prompts
    seed: int = 42

    # Tool types the model must learn to distinguish
    tool_types: tuple[str, ...] = ("calculator", "lookup", "datetime", "unit_conversion")


@dataclass(frozen=True)
class ModelConfig:
    """GPT-2 Small architecture constants and special tokens."""
    model_name: str = "gpt2"
    n_layers: int = 12
    n_heads: int = 12
    d_model: int = 768

    # TransformerLens model name (used for HookedTransformer.from_pretrained)
    tl_model_name: str = "gpt2-small"

    # Special tokens injected during fine-tuning
    tool_call_token: str = "<|tool_call|>"
    no_tool_token: str = "<|no_tool|>"


@dataclass(frozen=True)
class TrainConfig:
    """Fine-tuning hyperparameters. Tuned for RTX 3060 12GB."""
    batch_size: int = 4
    gradient_accumulation_steps: int = 4  # effective batch = 16
    epochs: int = 3
    lr: float = 5e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    fp16: bool = True
    gradient_checkpointing: bool = True
    seed: int = 42

    # Early stopping: halt if val loss doesn't improve for this many eval steps
    patience: int = 5
    eval_every_n_steps: int = 50


@dataclass(frozen=True)
class AnalysisConfig:
    """Parameters for interpretability experiments."""
    n_patching_pairs: int = 50       # minimal pairs for activation patching
    patching_batch_size: int = 10    # process patches in batches to fit VRAM
    sae_repo_id: str = "jbloom/GPT2-Small-SAEs-Reformatted"
    sae_top_k_features: int = 20     # top differentially-activating features to report
    cohen_d_threshold: float = 0.5   # minimum effect size to consider a feature "interesting"

    # Circuit validation
    ablation_performance_threshold: float = 0.80  # circuit must retain this fraction of full perf
    max_circuit_heads: int = 30                    # circuit should use fewer heads than this


@dataclass(frozen=True)
class PathConfig:
    """All filesystem paths. Derived from PROJECT_ROOT so the project is relocatable."""
    project_root: Path = PROJECT_ROOT
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "results" / "data")
    checkpoint_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "checkpoints")
    results_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "results")
    figures_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "results" / "figures")
    logs_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "results" / "logs")

    def ensure_dirs(self) -> None:
        """Create all output directories if they don't exist."""
        for p in [self.data_dir, self.checkpoint_dir, self.results_dir,
                  self.figures_dir, self.logs_dir]:
            p.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level config aggregating all sub-configs."""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    paths: PathConfig = field(default_factory=PathConfig)

    def __post_init__(self) -> None:
        self.paths.ensure_dirs()


# Module-level singleton — import this everywhere
CONFIG = ExperimentConfig()

# Tool-Call Mechanistic Interpretability

Mechanistic interpretability project on **tool-calling decisions** in a fine-tuned GPT-2 Small model.

The core question is: *how does a model decide to call a tool vs answer directly?*  
This repo includes data generation, fine-tuning, activation patching, DLA, SAE analysis, circuit ablations, and follow-up robustness/causal-control experiments.

## What This Repo Contains

- Confound-balanced synthetic dataset generation (`data/`)
- GPT-2 fine-tuning pipeline (`finetune/`, `run_pipeline.py`)
- Interpretability analyses:
  - Activation patching (`analysis/activation_patching.py`)
  - Direct logit attribution (`analysis/logit_attribution.py`)
  - SAE feature analysis (`analysis/sae_features.py`)
  - Circuit synthesis + ablation (`analysis/circuit_discovery.py`)
- Follow-up scripts (`scripts/`):
  - `deep_analysis.py`
  - `training_dynamics.py`
  - `causal_positive_control.py`
  - `patching_seed_robustness.py`
- Tests (`tests/`)
- Main writeup/results summary (`RESULTS.md`)

## Quickstart

```bash
pip install -r requirements.txt
```

Run full pipeline:

```bash
python run_pipeline.py
```

Run analysis-only (headless-safe):

```bash
python run_pipeline.py --phase analysis --skip-visualization
```

Run follow-up analyses:

```bash
python scripts/deep_analysis.py
python scripts/causal_positive_control.py
python scripts/patching_seed_robustness.py
```

Run tests:

```bash
pytest -q
```

## Reproducibility Notes

- Dataset splits are deterministic via config seeds.
- Analysis paths enforce unlabeled decision prompts for leakage safety.
- Positive controls and seed-robustness checks are included in `scripts/`.

## Key Files

- `run_pipeline.py`: end-to-end orchestrator
- `configs/experiment_config.py`: centralized config
- `RESULTS.md`: detailed findings and limitations

## Hardware/Runtime

Designed for single-GPU runs (originally RTX 3060 12GB), but can run on CPU (slower).

---

If you use this project, start with `RESULTS.md` for the full experimental narrative and caveats.

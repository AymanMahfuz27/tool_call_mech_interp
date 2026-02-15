"""
Main orchestrator for the tool-calling mechanistic interpretability pipeline.

Architecture: Runs all experiment phases sequentially — data generation, fine-tuning,
activation patching, DLA, SAE analysis, circuit synthesis, and visualization. Each phase
logs its results and checkpoints intermediate outputs so crashed runs can resume.

Usage:
    python run_pipeline.py                    # Run all phases
    python run_pipeline.py --phase finetune   # Run from a specific phase onward
    python run_pipeline.py --phase analysis   # Skip to analysis (requires checkpoint)

The pipeline is designed for a single-GPU setup (RTX 3060 12GB). It clears GPU cache
between phases and logs VRAM usage at each transition to catch memory leaks early.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import GPT2LMHeadModel

from configs.experiment_config import CONFIG
from data.synthetic_generator import generate_dataset, validate_dataset, format_decision_prompt
from data.token_utils import setup_tokenizer, get_decision_token_ids, extend_model_embeddings
from data.dataset_loader import create_dataloaders
from finetune.model_utils import init_model_and_tokenizer, load_checkpoint
from finetune.trainer import Trainer
from finetune.evaluator import evaluate_test_set
from utils.logging_utils import setup_logger, log_phase_start, log_phase_end, log_metrics
from utils.memory_utils import log_memory, clear_gpu_cache


PHASES = ["data", "finetune", "analysis", "visualize"]


def run_data_phase(logger) -> tuple[list, list, list]:
    """Phase 1-2: Generate and validate the synthetic dataset.

    Post: returns (train_examples, val_examples, test_examples) as raw ToolExample lists.
          Also saves the dataset to disk for reproducibility.
    """
    log_phase_start(logger, "data_generation")

    examples = generate_dataset()
    balance_stats = validate_dataset(examples)
    logger.info("Generated %d examples, validation passed", len(examples))
    logger.info("Confound balance: %s", balance_stats)

    # Save raw dataset
    data_path = CONFIG.paths.data_dir / "dataset.json"
    with open(data_path, "w") as f:
        json.dump(
            [{"prompt": e.prompt, "label": e.label, "tool_type": e.tool_type,
              "formatted": e.formatted} for e in examples],
            f, indent=2,
        )
    logger.info("Saved dataset to %s", data_path)

    # Split — we need the raw examples for per-tool-type evaluation later
    n = len(examples)
    n_train = int(n * CONFIG.data.train_ratio)
    n_val = int(n * CONFIG.data.val_ratio)

    # Use same deterministic shuffle as dataset_loader
    generator = torch.Generator().manual_seed(CONFIG.data.seed)
    indices = torch.randperm(n, generator=generator).tolist()
    shuffled = [examples[i] for i in indices]

    train_examples = shuffled[:n_train]
    val_examples = shuffled[n_train:n_train + n_val]
    test_examples = shuffled[n_train + n_val:]

    log_phase_end(logger, "data_generation", {
        "n_total": n, "n_train": len(train_examples),
        "n_val": len(val_examples), "n_test": len(test_examples),
    })

    return train_examples, val_examples, test_examples


def run_finetune_phase(logger, examples) -> Path:
    """Phase 3: Fine-tune GPT-2 Small on the tool-calling task.

    Pre: examples is a non-empty list of ToolExamples.
    Post: returns path to best checkpoint. Model achieves >85% test accuracy or logs a warning.
    """
    log_phase_start(logger, "fine_tuning")
    log_memory(logger, "finetune_start")

    model, tokenizer = init_model_and_tokenizer(CONFIG)
    train_loader, val_loader, test_loader = create_dataloaders(examples, tokenizer)

    trainer = Trainer(model, tokenizer, train_loader, val_loader, CONFIG)
    history = trainer.train()

    # Evaluate on test set
    checkpoint_path = CONFIG.paths.checkpoint_dir / "best"
    if checkpoint_path.exists():
        checkpoint = load_checkpoint(checkpoint_path)
        model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    test_results = evaluate_test_set(model, tokenizer, test_loader, CONFIG)
    logger.info("Test accuracy: %.4f (tool=%.4f, no_tool=%.4f)",
                test_results["accuracy"], test_results["tool_accuracy"],
                test_results["no_tool_accuracy"])

    if test_results["accuracy"] < 0.85:
        logger.warning(
            "Test accuracy %.4f is below 85%% target — interpretability results "
            "may be unreliable. Consider adjusting hyperparameters.",
            test_results["accuracy"],
        )

    # Save test results
    results_path = CONFIG.paths.results_dir / "finetune_results.json"
    with open(results_path, "w") as f:
        json.dump({**test_results, "history": history}, f, indent=2, default=str)

    clear_gpu_cache()
    log_phase_end(logger, "fine_tuning", {
        "test_accuracy": test_results["accuracy"],
        "checkpoint": str(checkpoint_path),
    })

    return checkpoint_path


def run_analysis_phase(logger, checkpoint_path: Path, test_examples: list) -> dict:
    """Phase 4-6: Activation patching, DLA, SAE analysis, and circuit synthesis.

    Pre: checkpoint_path points to a valid fine-tuned model checkpoint.
    Post: returns comprehensive results dict and saves to disk.
    """
    import transformer_lens

    log_phase_start(logger, "analysis")
    log_memory(logger, "analysis_start")

    from finetune.model_utils import load_model_for_analysis
    from analysis.activation_patching import run_activation_patching, generate_patching_pairs
    from analysis.logit_attribution import compute_dla
    from analysis.circuit_discovery import (
        identify_circuit_heads, ablate_non_circuit, ablate_circuit,
        synthesize_results, save_results,
    )

    # Load fine-tuned model into TransformerLens
    # Keep HF model on CPU — TransformerLens handles device placement internally
    # during layer norm folding and weight conversion
    hf_model, tokenizer = load_model_for_analysis(checkpoint_path)
    hf_model.cpu()

    # Convert HuggingFace model to TransformerLens HookedTransformer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tl_model = transformer_lens.HookedTransformer.from_pretrained(
        CONFIG.model.tl_model_name,
        hf_model=hf_model,
        tokenizer=tokenizer,
        device=device,
        local_files_only=True,
    )
    tl_model.eval()
    logger.info("Loaded fine-tuned model into TransformerLens")
    log_memory(logger, "model_loaded")

    # Prepare prompts for analysis
    tool_prompts = [format_decision_prompt(e.prompt) for e in test_examples if e.label == "tool_call"][:50]
    no_tool_prompts = [format_decision_prompt(e.prompt) for e in test_examples if e.label == "no_tool"][:50]
    all_prompts = tool_prompts + no_tool_prompts

    # --- Phase 4: Activation Patching ---
    log_phase_start(logger, "activation_patching")
    pairs = generate_patching_pairs(n=CONFIG.analysis.n_patching_pairs, seed=CONFIG.data.seed)
    patching_scores = run_activation_patching(tl_model, pairs, tokenizer, CONFIG)
    logger.info("Patching complete. Top head: L%dH%d (score=%.4f)",
                *np.unravel_index(patching_scores.argmax(), patching_scores.shape),
                patching_scores.max())
    log_phase_end(logger, "activation_patching", {"max_score": float(patching_scores.max())})
    clear_gpu_cache()

    # --- Phase 4b: Direct Logit Attribution ---
    log_phase_start(logger, "logit_attribution")
    dla_result = compute_dla(tl_model, all_prompts[:30], tokenizer, CONFIG)
    head_dla = dla_result["head_dla"]
    logger.info("DLA complete. Top head: L%dH%d (score=%.4f)",
                *np.unravel_index(np.abs(head_dla).argmax(), head_dla.shape),
                np.abs(head_dla).max())
    log_phase_end(logger, "logit_attribution", {"max_dla": float(np.abs(head_dla).max())})
    clear_gpu_cache()

    # --- Phase 5: SAE Feature Analysis ---
    sae_results = {"top_features": [], "layer": None}
    log_phase_start(logger, "sae_analysis")
    try:
        from analysis.sae_features import load_sae_for_layer, analyze_layer

        # Focus on the layer with highest patching importance
        layer_importance = patching_scores.sum(axis=1)
        target_layer = int(np.argmax(layer_importance))
        logger.info("SAE analysis targeting layer %d (highest patching importance)", target_layer)

        sae = load_sae_for_layer(target_layer, CONFIG)
        sae_results = analyze_layer(
            tl_model, sae, tool_prompts[:30], no_tool_prompts[:30], tokenizer, CONFIG,
        )
        logger.info("SAE analysis found %d significant features", sae_results["n_significant"])
    except Exception as e:
        # SAE loading may fail if pretrained SAEs aren't downloaded yet —
        # this shouldn't block the rest of the analysis
        logger.warning("SAE analysis failed (non-fatal): %s", e)
    log_phase_end(logger, "sae_analysis", {"n_features": sae_results.get("n_significant", 0)})
    clear_gpu_cache()

    # --- Phase 6: Circuit Synthesis ---
    log_phase_start(logger, "circuit_synthesis")
    circuit_heads = identify_circuit_heads(patching_scores, head_dla)
    logger.info("Proposed circuit: %d heads", len(circuit_heads))

    # Ablation validation — use balanced mix of tool + no-tool prompts
    ablation_cases = (
        [{"prompt": p, "is_tool": True} for p in tool_prompts[:15]]
        + [{"prompt": p, "is_tool": False} for p in no_tool_prompts[:15]]
    )
    sufficiency = ablate_non_circuit(
        tl_model, circuit_heads, ablation_cases, tokenizer, CONFIG,
    )
    necessity = ablate_circuit(
        tl_model, circuit_heads, ablation_cases, tokenizer, CONFIG,
    )

    ablation_results = {"sufficiency": sufficiency, "necessity": necessity}
    logger.info("Sufficiency accuracy: %.4f | Necessity accuracy: %.4f",
                sufficiency["accuracy"], necessity["accuracy"])

    results = synthesize_results(
        patching_scores, head_dla, sae_results, circuit_heads, ablation_results,
    )

    results_path = CONFIG.paths.results_dir / "full_results.json"
    save_results(results, results_path)
    logger.info("Full results saved to %s", results_path)

    log_phase_end(logger, "circuit_synthesis", {
        "n_circuit_heads": len(circuit_heads),
        "sufficiency_acc": sufficiency["accuracy"],
        "necessity_acc": necessity["accuracy"],
    })

    return results


def run_visualization_phase(logger, results: dict) -> None:
    """Phase 7: Generate all plots from the analysis results.

    Pre: results dict contains patching_scores, dla_scores, circuit info, and SAE features.
    Post: all figures saved to CONFIG.paths.figures_dir.
    """
    log_phase_start(logger, "visualization")

    from visualization.heatmaps import plot_patching_heatmap, plot_dla_heatmap, plot_combined_importance
    from visualization.feature_plots import plot_feature_ranking

    figures_dir = CONFIG.paths.figures_dir

    patching = np.array(results["patching_scores"])
    dla = np.array(results["dla_scores"])

    plot_patching_heatmap(patching, "Activation Patching Importance", figures_dir / "patching_heatmap")
    plot_dla_heatmap(dla, "Direct Logit Attribution", figures_dir / "dla_heatmap")
    plot_combined_importance(patching, dla, figures_dir / "combined_importance")
    logger.info("Generated heatmap plots")

    # SAE feature ranking (if available)
    top_features = results.get("top_sae_features", [])
    if top_features:
        feature_ids = [f["feature_id"] for f in top_features]
        cohen_ds = [f["cohen_d"] for f in top_features]
        sae_layer = results.get("sae_layer", 0)
        plot_feature_ranking(feature_ids, cohen_ds, sae_layer, figures_dir / "sae_feature_ranking")
        logger.info("Generated SAE feature plots")

    log_phase_end(logger, "visualization", {"n_plots": 3 + int(bool(top_features))})


def main():
    parser = argparse.ArgumentParser(description="Run the tool-calling interpretability pipeline")
    parser.add_argument(
        "--phase", choices=PHASES, default="data",
        help="Phase to start from (default: data = run everything)",
    )
    parser.add_argument(
        "--skip-visualization",
        action="store_true",
        help="Skip plot generation (useful in headless/offline environments).",
    )
    args = parser.parse_args()

    logger = setup_logger("pipeline", CONFIG.paths.logs_dir)
    logger.info("Starting pipeline from phase '%s'", args.phase)
    start_time = time.time()

    start_idx = PHASES.index(args.phase)

    # Phase 1-2: Data
    test_examples = []
    all_examples = []
    if start_idx <= 0:
        train_ex, val_ex, test_ex = run_data_phase(logger)
        test_examples = test_ex
        all_examples = train_ex + val_ex + test_ex

    # Phase 3: Fine-tuning
    checkpoint_path = CONFIG.paths.checkpoint_dir / "best"
    if start_idx <= 1:
        if not all_examples:
            # Load from saved dataset
            data_path = CONFIG.paths.data_dir / "dataset.json"
            if not data_path.exists():
                logger.error("No dataset found at %s — run data phase first", data_path)
                sys.exit(1)
            from data.synthetic_generator import ToolExample
            with open(data_path) as f:
                raw = json.load(f)
            all_examples = [ToolExample(**e) for e in raw]
        checkpoint_path = run_finetune_phase(logger, all_examples)

    # Phase 4-6: Analysis
    results = {}
    if start_idx <= 2:
        if not checkpoint_path.exists():
            logger.error("No checkpoint at %s — run finetune phase first", checkpoint_path)
            sys.exit(1)
        if not test_examples:
            # Reconstruct test split
            data_path = CONFIG.paths.data_dir / "dataset.json"
            from data.synthetic_generator import ToolExample
            with open(data_path) as f:
                raw = json.load(f)
            all_ex = [ToolExample(**e) for e in raw]
            n = len(all_ex)
            n_train = int(n * CONFIG.data.train_ratio)
            n_val = int(n * CONFIG.data.val_ratio)
            generator = torch.Generator().manual_seed(CONFIG.data.seed)
            indices = torch.randperm(n, generator=generator).tolist()
            test_examples = [all_ex[i] for i in indices[n_train + n_val:]]

        results = run_analysis_phase(logger, checkpoint_path, test_examples)

    # Phase 7: Visualization
    if start_idx <= 3 and not args.skip_visualization:
        if not results:
            results_path = CONFIG.paths.results_dir / "full_results.json"
            if not results_path.exists():
                logger.error("No results at %s — run analysis phase first", results_path)
                sys.exit(1)
            with open(results_path) as f:
                results = json.load(f)
        run_visualization_phase(logger, results)
    elif start_idx <= 3 and args.skip_visualization:
        logger.info("Skipping visualization phase (--skip-visualization)")

    elapsed = time.time() - start_time
    logger.info("Pipeline complete in %.1f seconds", elapsed)


if __name__ == "__main__":
    main()

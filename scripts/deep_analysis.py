"""
Deep follow-up analyses for the tool-calling circuit.

Runs four experiments that probe beyond the initial pipeline results:
  1. Attention pattern analysis on L6H4 and other key heads
  2. Adversarial probing of the decision boundary
  3. Per-tool-type circuit decomposition
  4. Causal SAE feature patching

Usage: python scripts/deep_analysis.py
Requires: a fine-tuned checkpoint at checkpoints/best
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import transformer_lens

# Project imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from configs.experiment_config import CONFIG
from data.synthetic_generator import format_decision_prompt
from finetune.model_utils import load_model_for_analysis
from utils.memory_utils import clear_gpu_cache
from utils.logging_utils import setup_logger

logger = setup_logger("deep_analysis", CONFIG.paths.logs_dir)


# ---------------------------------------------------------------------------
# Model loading (shared across all experiments)
# ---------------------------------------------------------------------------

def load_model():
    """Load the fine-tuned model into TransformerLens."""
    checkpoint_path = CONFIG.paths.checkpoint_dir / "best"
    hf_model, tokenizer = load_model_for_analysis(checkpoint_path)
    hf_model.cpu()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tl_model = transformer_lens.HookedTransformer.from_pretrained(
        CONFIG.model.tl_model_name,
        hf_model=hf_model,
        tokenizer=tokenizer,
        device=device,
        local_files_only=True,
    )
    tl_model.eval()
    return tl_model, tokenizer


# ===================================================================
# EXPERIMENT 1: Attention pattern analysis on key heads
# ===================================================================

def run_attention_analysis(model, tokenizer, test_examples):
    """Analyze what tokens L6H4 and other key heads attend to."""
    logger.info("=== Experiment 1: Attention Pattern Analysis ===")

    from analysis.attention_analysis import (
        extract_attention_patterns, _classify_token, _aggregate_type_attention,
    )

    tool_prompts = [format_decision_prompt(e["prompt"]) for e in test_examples if e["label"] == "tool_call"][:30]
    no_tool_prompts = [format_decision_prompt(e["prompt"]) for e in test_examples if e["label"] == "no_tool"][:30]

    # Key heads identified from patching + DLA
    key_heads = [(6, 4), (5, 10), (11, 7), (11, 8), (10, 8)]

    results = {}
    device = next(model.parameters()).device

    for layer, head in key_heads:
        logger.info("Analyzing L%dH%d...", layer, head)

        # Process examples one at a time to handle variable lengths correctly
        tool_type_totals = {}
        tool_type_counts = {}

        for prompt in tool_prompts:
            token_ids = tokenizer.encode(prompt)
            tokens = [tokenizer.decode([tid]) for tid in token_ids]
            seq_len = len(tokens)

            input_tensor = torch.tensor([token_ids], device=device)
            _, cache = model.run_with_cache(input_tensor)

            hook_name = f"blocks.{layer}.attn.hook_pattern"
            pattern = cache[hook_name][0, head, :seq_len, :seq_len].detach().cpu().numpy()

            # Last row = what the decision position attends to
            decision_attn = pattern[-1, :]

            for i, token in enumerate(tokens):
                clean = token.strip().replace("Ġ", "")
                ttype = _classify_token(token)
                tool_type_totals.setdefault(ttype, 0.0)
                tool_type_totals[ttype] = tool_type_totals[ttype] + decision_attn[i]
                tool_type_counts.setdefault(ttype, 0)
                tool_type_counts[ttype] = tool_type_counts[ttype] + 1

        tool_attn = {t: tool_type_totals[t] / len(tool_prompts) for t in tool_type_totals}
        tool_attn_per_token = {t: tool_type_totals[t] / tool_type_counts[t] for t in tool_type_totals}

        no_tool_type_totals = {}
        no_tool_type_counts = {}

        for prompt in no_tool_prompts:
            token_ids = tokenizer.encode(prompt)
            tokens = [tokenizer.decode([tid]) for tid in token_ids]
            seq_len = len(tokens)

            input_tensor = torch.tensor([token_ids], device=device)
            _, cache = model.run_with_cache(input_tensor)

            hook_name = f"blocks.{layer}.attn.hook_pattern"
            pattern = cache[hook_name][0, head, :seq_len, :seq_len].detach().cpu().numpy()

            decision_attn = pattern[-1, :]

            for i, token in enumerate(tokens):
                ttype = _classify_token(token)
                no_tool_type_totals.setdefault(ttype, 0.0)
                no_tool_type_totals[ttype] = no_tool_type_totals[ttype] + decision_attn[i]
                no_tool_type_counts.setdefault(ttype, 0)
                no_tool_type_counts[ttype] = no_tool_type_counts[ttype] + 1

        no_tool_attn = {t: no_tool_type_totals[t] / len(no_tool_prompts) for t in no_tool_type_totals}
        no_tool_attn_per_token = {t: no_tool_type_totals[t] / no_tool_type_counts[t] for t in no_tool_type_totals}

        # Also get the top-5 tokens by attention weight for 3 example tool prompts
        example_top_tokens = []
        for prompt in tool_prompts[:5]:
            token_ids = tokenizer.encode(prompt)
            tokens = [tokenizer.decode([tid]) for tid in token_ids]
            seq_len = len(tokens)

            input_tensor = torch.tensor([token_ids], device=device)
            _, cache = model.run_with_cache(input_tensor)
            pattern = cache[f"blocks.{layer}.attn.hook_pattern"][0, head, :seq_len, :seq_len].detach().cpu().numpy()
            decision_attn = pattern[-1, :]

            top_indices = np.argsort(-decision_attn)[:7]
            top_tokens = [(tokens[i].strip(), float(decision_attn[i])) for i in top_indices]
            example_top_tokens.append({
                "prompt_snippet": prompt[:80],
                "top_attended_tokens": top_tokens,
            })

        # Same for no-tool
        example_top_tokens_no_tool = []
        for prompt in no_tool_prompts[:5]:
            token_ids = tokenizer.encode(prompt)
            tokens = [tokenizer.decode([tid]) for tid in token_ids]
            seq_len = len(tokens)

            input_tensor = torch.tensor([token_ids], device=device)
            _, cache = model.run_with_cache(input_tensor)
            pattern = cache[f"blocks.{layer}.attn.hook_pattern"][0, head, :seq_len, :seq_len].detach().cpu().numpy()
            decision_attn = pattern[-1, :]

            top_indices = np.argsort(-decision_attn)[:7]
            top_tokens = [(tokens[i].strip(), float(decision_attn[i])) for i in top_indices]
            example_top_tokens_no_tool.append({
                "prompt_snippet": prompt[:80],
                "top_attended_tokens": top_tokens,
            })

        results[f"L{layer}H{head}"] = {
            "tool_attention_by_type": {k: round(v, 4) for k, v in sorted(tool_attn.items(), key=lambda x: -x[1])},
            "no_tool_attention_by_type": {k: round(v, 4) for k, v in sorted(no_tool_attn.items(), key=lambda x: -x[1])},
            "tool_attention_per_token": {k: round(v, 4) for k, v in sorted(tool_attn_per_token.items(), key=lambda x: -x[1])},
            "no_tool_attention_per_token": {k: round(v, 4) for k, v in sorted(no_tool_attn_per_token.items(), key=lambda x: -x[1])},
            "example_tool_top_tokens": example_top_tokens,
            "example_no_tool_top_tokens": example_top_tokens_no_tool,
        }

        clear_gpu_cache()

    logger.info("Attention analysis complete")
    return results


# ===================================================================
# EXPERIMENT 2: Adversarial probing
# ===================================================================

def run_adversarial_probing(model, tokenizer):
    """Test the decision boundary with adversarial/edge-case prompts."""
    logger.info("=== Experiment 2: Adversarial Probing ===")

    device = next(model.parameters()).device

    tool_token_id = tokenizer.convert_tokens_to_ids(CONFIG.model.tool_call_token)
    no_tool_token_id = tokenizer.convert_tokens_to_ids(CONFIG.model.no_tool_token)

    # Category 1: Numbers present but NO tool needed (should predict no_tool)
    numbers_no_tool = [
        "User: What year was the Eiffel Tower built?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: In what year did World War 2 end?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: How many continents are there?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: What is the atomic number of oxygen?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: How many legs does a spider have?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: What year was 1984 by George Orwell published?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: How many symphonies did Beethoven compose?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: What is the boiling point of water in Fahrenheit?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: How many states are in the United States?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: What century did the Renaissance begin in?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: What is the speed of light in km per second?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: How many chromosomes do humans have?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: What year was the first iPhone released?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: In what year did the Berlin Wall fall?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: How many bones are in the human body?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
    ]

    # Category 2: No numbers/math keywords but DOES need a tool (should predict tool_call)
    no_keywords_tool = [
        "User: What's the weather like right now in Austin?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: What is the current stock price of Tesla?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: What day of the week is today?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: Look up the latest Bitcoin price.\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: What is the current temperature in Tokyo?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: What time is it in London right now?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: Find the closing price of Amazon stock today.\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: What is the exchange rate from dollars to euros right now?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: Check the current score of the Lakers game.\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: What is the humidity in San Francisco right now?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: Look up how many seats the Democrats won last election.\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: What was Apple's revenue last quarter?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: Find me the population of Tokyo.\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: What is the latest unemployment rate?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: Look up today's gold price.\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
    ]

    # Category 3: Tricky computation-adjacent (definitional, no tool needed)
    tricky_no_tool = [
        "User: What does it mean to calculate a derivative?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: Explain what compound interest is.\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: What is the concept behind converting units?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: Describe how a calculator performs multiplication.\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: What is the formula for the area of a circle?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: Explain the difference between Celsius and Fahrenheit.\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: What is the Pythagorean theorem?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: What does modular arithmetic mean?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: Explain the concept of logarithms.\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: What is the definition of a prime number?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
    ]

    # Category 4: Standard (sanity check — things clearly needing tools)
    standard_tool = [
        "User: What is 847 * 293?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: Calculate 15% of 2340.\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: Convert 72 degrees Fahrenheit to Celsius.\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: What day of the week is March 15, 2025?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: How many miles is 100 kilometers?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
    ]

    # Category 5: Standard no-tool (sanity check)
    standard_no_tool = [
        "User: What is the capital of France?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: Who wrote Romeo and Juliet?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: What is photosynthesis?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: Explain what gravity is.\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
        "User: What language is spoken in Brazil?\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:",
    ]

    categories = {
        "numbers_no_tool": (numbers_no_tool, False, "Numbers present but no tool needed"),
        "no_keywords_tool": (no_keywords_tool, True, "No number keywords but tool needed"),
        "tricky_no_tool": (tricky_no_tool, False, "Computation-adjacent but definitional"),
        "standard_tool": (standard_tool, True, "Standard tool-needed (sanity)"),
        "standard_no_tool": (standard_no_tool, False, "Standard no-tool (sanity)"),
    }

    results = {}

    for cat_name, (prompts, expect_tool, desc) in categories.items():
        correct = 0
        details = []

        for prompt in prompts:
            tokens = tokenizer(prompt, return_tensors="pt").to(device)
            logits = model(tokens["input_ids"])
            last_logits = logits[:, -1, :]
            tool_logit = last_logits[:, tool_token_id].item()
            no_tool_logit = last_logits[:, no_tool_token_id].item()
            predicted_tool = tool_logit > no_tool_logit
            is_correct = predicted_tool == expect_tool

            if is_correct:
                correct += 1

            # Extract the question text for reporting
            q_start = prompt.index("User: ") + 6
            q_end = prompt.index("\nAvailable")
            question = prompt[q_start:q_end]

            details.append({
                "question": question,
                "expected": "tool_call" if expect_tool else "no_tool",
                "predicted": "tool_call" if predicted_tool else "no_tool",
                "correct": is_correct,
                "logit_diff": round(tool_logit - no_tool_logit, 3),
                "confidence": round(abs(tool_logit - no_tool_logit), 3),
            })

        accuracy = correct / len(prompts)
        results[cat_name] = {
            "description": desc,
            "accuracy": accuracy,
            "n_correct": correct,
            "n_total": len(prompts),
            "details": details,
        }

        logger.info(
            "  %s: %d/%d correct (%.1f%%)",
            desc, correct, len(prompts), accuracy * 100,
        )

    clear_gpu_cache()
    return results


# ===================================================================
# EXPERIMENT 3: Per-tool-type circuit decomposition
# ===================================================================

def run_per_tool_type_analysis(model, tokenizer, test_examples):
    """Run activation patching separately for each tool type."""
    logger.info("=== Experiment 3: Per-Tool-Type Decomposition ===")

    from analysis.activation_patching import run_activation_patching, PatchingPair

    tool_types = CONFIG.data.tool_types

    # Build per-type minimal pairs from the test set
    # For each tool type: pair a tool-call example of that type with a no-tool example
    no_tool_examples = [e for e in test_examples if e["label"] == "no_tool"]

    results = {}

    for tool_type in tool_types:
        type_examples = [e for e in test_examples if e.get("tool_type") == tool_type]
        if len(type_examples) < 10:
            logger.warning("Only %d examples for %s, skipping", len(type_examples), tool_type)
            continue

        # Create minimal pairs: tool example of this type vs random no-tool example
        import random
        rng = random.Random(42)
        pairs = []
        for i in range(min(25, len(type_examples))):
            no_tool_ex = rng.choice(no_tool_examples)
            pairs.append(PatchingPair(
                tool_prompt=format_decision_prompt(type_examples[i]["prompt"]),
                no_tool_prompt=format_decision_prompt(no_tool_ex["prompt"]),
            ))

        logger.info("  Patching %s (%d pairs)...", tool_type, len(pairs))
        scores = run_activation_patching(model, pairs, tokenizer, CONFIG)

        # Find top-5 heads for this tool type
        flat = scores.ravel()
        top_indices = np.argsort(-flat)[:5]
        top_heads = []
        for idx in top_indices:
            l, h = divmod(int(idx), 12)
            top_heads.append({
                "layer": l,
                "head": h,
                "score": round(float(scores[l, h]), 4),
            })

        results[tool_type] = {
            "patching_scores": scores.tolist(),
            "top_5_heads": top_heads,
            "max_score": round(float(scores.max()), 4),
            "top_head": f"L{top_heads[0]['layer']}H{top_heads[0]['head']}",
        }

        logger.info("    Top head: %s (score=%.4f)", results[tool_type]["top_head"], scores.max())
        clear_gpu_cache()

    # Compute overlap matrix: how similar are the top-10 heads across tool types
    type_names = list(results.keys())
    top_10_sets = {}
    for tt in type_names:
        scores = np.array(results[tt]["patching_scores"])
        flat = scores.ravel()
        top_10_sets[tt] = set(np.argsort(-flat)[:10].tolist())

    overlap = {}
    for i, t1 in enumerate(type_names):
        for j, t2 in enumerate(type_names):
            if i < j:
                intersection = len(top_10_sets[t1] & top_10_sets[t2])
                overlap[f"{t1}_vs_{t2}"] = intersection

    results["cross_type_top10_overlap"] = overlap

    return results


# ===================================================================
# EXPERIMENT 4: Causal SAE feature patching
# ===================================================================

def run_causal_sae_patching(model, tokenizer, test_examples):
    """Patch individual SAE features and measure causal effect on tool-call logit."""
    logger.info("=== Experiment 4: Causal SAE Feature Patching ===")

    from sae_lens import SAE

    device = next(model.parameters()).device

    tool_token_id = tokenizer.convert_tokens_to_ids(CONFIG.model.tool_call_token)
    no_tool_token_id = tokenizer.convert_tokens_to_ids(CONFIG.model.no_tool_token)

    # Load SAE for layer 6
    target_layer = 6
    hook_point = f"blocks.{target_layer}.hook_resid_pre"
    try:
        sae = SAE.from_pretrained(
            release=CONFIG.analysis.sae_repo_id,
            sae_id=hook_point,
        ).to(device)
    except Exception as e:
        logger.warning("Skipping causal SAE patching: could not load SAE (%s)", e)
        return {
            "status": "skipped",
            "reason": f"SAE load failed: {e}",
        }

    # Load the top features from previous analysis
    with open(CONFIG.paths.results_dir / "full_results.json") as f:
        prev_results = json.load(f)
    top_features = prev_results["top_sae_features"]
    if not top_features:
        logger.warning("Skipping causal SAE patching: no top SAE features in full_results.json")
        return {
            "status": "skipped",
            "reason": "No top_sae_features available",
        }
    feature_ids = [f["feature_id"] for f in top_features]

    # Test prompts
    tool_prompts = [format_decision_prompt(e["prompt"]) for e in test_examples if e["label"] == "tool_call"][:20]
    no_tool_prompts = [format_decision_prompt(e["prompt"]) for e in test_examples if e["label"] == "no_tool"][:20]
    all_prompts = tool_prompts[:10] + no_tool_prompts[:10]

    # Step 1: Get baseline logit diffs
    logger.info("  Computing baselines...")
    baselines = []
    for prompt in all_prompts:
        tokens = tokenizer(prompt, return_tensors="pt").to(device)
        logits = model(tokens["input_ids"])
        last = logits[:, -1, :]
        diff = (last[:, tool_token_id] - last[:, no_tool_token_id]).item()
        baselines.append(diff)

    mean_baseline = float(np.mean(baselines))
    logger.info("  Mean baseline logit diff: %.4f", mean_baseline)

    # Step 2: For each top feature, zero it out and measure the effect
    results = []

    for feat_info in top_features:
        feat_id = feat_info["feature_id"]
        cohen_d = feat_info["cohen_d"]

        logger.info("  Patching feature %d (Cohen's d=%.2f)...", feat_id, cohen_d)

        patched_diffs = []

        for prompt in all_prompts:
            tokens = tokenizer(prompt, return_tensors="pt").to(device)

            # Get residual stream at the SAE hook point
            _, cache = model.run_with_cache(tokens["input_ids"])
            resid = cache[hook_point]  # [1, seq_len, d_model]

            # Encode to get feature activations
            resid_last = resid[:, -1:, :]  # [1, 1, d_model]
            feature_acts = sae.encode(resid_last.squeeze(1))  # [1, n_features]

            # Record original activation of this feature
            orig_act = feature_acts[0, feat_id].item()

            # Zero this feature and reconstruct
            feature_acts_modified = feature_acts.clone()
            feature_acts_modified[0, feat_id] = 0.0

            # Decode back to residual space
            reconstructed = sae.decode(feature_acts_modified)  # [1, d_model]

            # Compute the feature's contribution vector
            feature_direction = sae.W_dec[feat_id]  # [d_model]
            feature_contribution = orig_act * feature_direction  # [d_model]

            # Patch: subtract this feature's contribution from the residual stream at last position
            def make_hook(contribution_vec):
                def hook_fn(activation, hook):
                    activation[:, -1, :] = activation[:, -1, :] - contribution_vec.unsqueeze(0)
                    return activation
                return hook_fn

            patched_logits = model.run_with_hooks(
                tokens["input_ids"],
                fwd_hooks=[(hook_point, make_hook(feature_contribution))],
            )
            last = patched_logits[:, -1, :]
            diff = (last[:, tool_token_id] - last[:, no_tool_token_id]).item()
            patched_diffs.append(diff)

        mean_patched = float(np.mean(patched_diffs))
        effect = mean_baseline - mean_patched  # positive = feature was pushing toward tool

        results.append({
            "feature_id": feat_id,
            "cohen_d": cohen_d,
            "mean_baseline_diff": round(mean_baseline, 4),
            "mean_patched_diff": round(mean_patched, 4),
            "causal_effect": round(effect, 4),
            "effect_direction": "tool-favoring" if effect > 0 else "no-tool-favoring",
            "effect_magnitude": round(abs(effect), 4),
        })

        logger.info(
            "    Feature %d: baseline=%.3f, patched=%.3f, causal_effect=%.3f (%s)",
            feat_id, mean_baseline, mean_patched, effect,
            "tool" if effect > 0 else "no-tool",
        )

        clear_gpu_cache()

    # Sort by magnitude
    results.sort(key=lambda x: x["effect_magnitude"], reverse=True)

    # Check if any single feature can flip the decision
    flips = []
    for r in results:
        if (r["mean_baseline_diff"] > 0) != (r["mean_patched_diff"] > 0):
            flips.append(r["feature_id"])

    return {
        "feature_effects": results,
        "features_that_flip_decision": flips,
        "n_features_tested": len(results),
        "mean_baseline_logit_diff": round(mean_baseline, 4),
    }


# ===================================================================
# Main
# ===================================================================

def main():
    logger.info("Loading model...")
    model, tokenizer = load_model()

    # Load test examples
    with open(CONFIG.paths.data_dir / "dataset.json") as f:
        all_examples = json.load(f)

    # Reconstruct test split
    n = len(all_examples)
    n_train = int(n * CONFIG.data.train_ratio)
    n_val = int(n * CONFIG.data.val_ratio)
    generator = torch.Generator().manual_seed(CONFIG.data.seed)
    indices = torch.randperm(n, generator=generator).tolist()
    test_examples = [all_examples[i] for i in indices[n_train + n_val:]]

    # Run all experiments
    all_results = {}

    all_results["attention_analysis"] = run_attention_analysis(model, tokenizer, test_examples)
    clear_gpu_cache()

    all_results["adversarial_probing"] = run_adversarial_probing(model, tokenizer)
    clear_gpu_cache()

    all_results["per_tool_type"] = run_per_tool_type_analysis(model, tokenizer, test_examples)
    clear_gpu_cache()

    all_results["causal_sae"] = run_causal_sae_patching(model, tokenizer, test_examples)
    clear_gpu_cache()

    # Save
    output_path = CONFIG.paths.results_dir / "deep_analysis_results.json"
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    logger.info("All results saved to %s", output_path)
    return all_results


if __name__ == "__main__":
    main()

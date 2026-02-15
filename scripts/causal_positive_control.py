"""
Positive controls for hook-based causal interventions.

This script validates that the intervention machinery can move logits on the
same prompt slice used in causal SAE patching.

Outputs:
  results/causal_positive_control.json
"""

import json
from pathlib import Path

import numpy as np
import torch
import transformer_lens

from configs.experiment_config import CONFIG
from data.synthetic_generator import format_decision_prompt
from finetune.model_utils import load_model_for_analysis


def main() -> None:
    with open(CONFIG.paths.data_dir / "dataset.json") as f:
        raw = json.load(f)

    n = len(raw)
    n_train = int(n * CONFIG.data.train_ratio)
    n_val = int(n * CONFIG.data.val_ratio)
    generator = torch.Generator().manual_seed(CONFIG.data.seed)
    indices = torch.randperm(n, generator=generator).tolist()
    test = [raw[i] for i in indices[n_train + n_val:]]

    tool_prompts = [
        format_decision_prompt(e["prompt"])
        for e in test
        if e["label"] == "tool_call"
    ][:10]
    no_tool_prompts = [
        format_decision_prompt(e["prompt"])
        for e in test
        if e["label"] == "no_tool"
    ][:10]
    prompts = tool_prompts + no_tool_prompts
    labels = [True] * len(tool_prompts) + [False] * len(no_tool_prompts)

    hf_model, tokenizer = load_model_for_analysis(CONFIG.paths.checkpoint_dir / "best")
    hf_model.cpu()
    model = transformer_lens.HookedTransformer.from_pretrained(
        CONFIG.model.tl_model_name,
        hf_model=hf_model,
        tokenizer=tokenizer,
        device="cpu",
        local_files_only=True,
    )
    model.eval()

    tool_id = tokenizer.convert_tokens_to_ids(CONFIG.model.tool_call_token)
    no_tool_id = tokenizer.convert_tokens_to_ids(CONFIG.model.no_tool_token)

    baseline_diffs = []
    baseline_acc = 0
    for prompt, is_tool in zip(prompts, labels):
        tokens = tokenizer(prompt, return_tensors="pt")["input_ids"]
        logits = model(tokens)
        diff = (logits[0, -1, tool_id] - logits[0, -1, no_tool_id]).item()
        baseline_diffs.append(diff)
        baseline_acc += int((diff > 0) == is_tool)

    def l2h1_ablate_hook(activation, hook):
        activation[:, :, 1, :] = 0.0
        return activation

    head_diffs = []
    head_acc = 0
    for prompt, is_tool in zip(prompts, labels):
        tokens = tokenizer(prompt, return_tensors="pt")["input_ids"]
        logits = model.run_with_hooks(
            tokens,
            fwd_hooks=[("blocks.2.attn.hook_z", l2h1_ablate_hook)],
        )
        diff = (logits[0, -1, tool_id] - logits[0, -1, no_tool_id]).item()
        head_diffs.append(diff)
        head_acc += int((diff > 0) == is_tool)

    def resid_zero_hook(activation, hook):
        activation[:, -1, :] = 0.0
        return activation

    resid_diffs = []
    resid_acc = 0
    for prompt, is_tool in zip(prompts, labels):
        tokens = tokenizer(prompt, return_tensors="pt")["input_ids"]
        logits = model.run_with_hooks(
            tokens,
            fwd_hooks=[("blocks.6.hook_resid_pre", resid_zero_hook)],
        )
        diff = (logits[0, -1, tool_id] - logits[0, -1, no_tool_id]).item()
        resid_diffs.append(diff)
        resid_acc += int((diff > 0) == is_tool)

    baseline = np.array(baseline_diffs)
    head = np.array(head_diffs)
    resid = np.array(resid_diffs)

    out = {
        "n_prompts": len(prompts),
        "baseline": {
            "mean_logit_diff": float(baseline.mean()),
            "std_logit_diff": float(baseline.std()),
            "accuracy": baseline_acc / len(prompts),
        },
        "positive_control_head_ablation": {
            "head": "L2H1",
            "mean_logit_diff": float(head.mean()),
            "std_logit_diff": float(head.std()),
            "accuracy": head_acc / len(prompts),
            "delta_mean_logit_diff": float(head.mean() - baseline.mean()),
            "mean_abs_logit_shift": float(np.mean(np.abs(head - baseline))),
        },
        "positive_control_resid_zero": {
            "hook_point": "blocks.6.hook_resid_pre",
            "mean_logit_diff": float(resid.mean()),
            "std_logit_diff": float(resid.std()),
            "accuracy": resid_acc / len(prompts),
            "delta_mean_logit_diff": float(resid.mean() - baseline.mean()),
            "mean_abs_logit_shift": float(np.mean(np.abs(resid - baseline))),
        },
    }

    out_path = CONFIG.paths.results_dir / "causal_positive_control.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

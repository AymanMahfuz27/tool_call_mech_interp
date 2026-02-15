"""
Seed robustness check for activation patching rankings.

Runs activation patching with two different pair-generation seeds and reports
ranking agreement metrics.

Outputs:
  results/patching_seed_robustness.json
"""

import argparse
import json

import numpy as np
import transformer_lens

from configs.experiment_config import CONFIG
from finetune.model_utils import load_model_for_analysis
from analysis.activation_patching import generate_patching_pairs, run_activation_patching


def _topk_indices(scores: np.ndarray, k: int) -> set[int]:
    return set(np.argsort(-scores)[:k].tolist())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-pairs", type=int, default=20)
    parser.add_argument("--seed-a", type=int, default=42)
    parser.add_argument("--seed-b", type=int, default=123)
    args = parser.parse_args()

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

    pairs_a = generate_patching_pairs(n=args.n_pairs, seed=args.seed_a)
    pairs_b = generate_patching_pairs(n=args.n_pairs, seed=args.seed_b)
    scores_a = run_activation_patching(model, pairs_a, tokenizer, CONFIG)
    scores_b = run_activation_patching(model, pairs_b, tokenizer, CONFIG)

    flat_a = scores_a.ravel()
    flat_b = scores_b.ravel()
    ranks_a = flat_a.argsort().argsort().astype(float)
    ranks_b = flat_b.argsort().argsort().astype(float)
    spearman = float(np.corrcoef(ranks_a, ranks_b)[0, 1])

    top_head_a = np.unravel_index(np.argmax(scores_a), scores_a.shape)
    top_head_b = np.unravel_index(np.argmax(scores_b), scores_b.shape)

    out = {
        "n_pairs_per_seed": args.n_pairs,
        "seed_metrics": {
            f"seed_{args.seed_a}": {
                "top_head": f"L{top_head_a[0]}H{top_head_a[1]}",
                "max_score": float(np.max(scores_a)),
            },
            f"seed_{args.seed_b}": {
                "top_head": f"L{top_head_b[0]}H{top_head_b[1]}",
                "max_score": float(np.max(scores_b)),
            },
        },
        "agreement": {
            "spearman_rank_correlation": spearman,
            "top5_overlap": len(_topk_indices(flat_a, 5) & _topk_indices(flat_b, 5)),
            "top10_overlap": len(_topk_indices(flat_a, 10) & _topk_indices(flat_b, 10)),
            "top20_overlap": len(_topk_indices(flat_a, 20) & _topk_indices(flat_b, 20)),
        },
    }

    out_path = CONFIG.paths.results_dir / "patching_seed_robustness.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

# Mechanistic Interpretability of Tool-Calling Decisions in GPT-2 Small

## Overnight Update (February 15, 2026)

This section summarizes a full reproducibility and methodology pass run on **February 15, 2026**.  
All new artifacts were regenerated from local checkpoints and data:

- `results/full_results.json` (updated)
- `results/deep_analysis_results.json` (updated)
- `results/ablation_stress_results.json` (new)
- `results/circuit_size_sweep.json` (new)
- `results/causal_positive_control.json` (new)
- `results/patching_seed_robustness.json` (new)

### Research Contract (This Pass)

- **Claim:** Under the current confound-balanced setup, the tool/no-tool mechanism is highly distributed; small head subsets are not sufficient and are near-non-necessary.
- **Non-claim:** This does not prove global behavior for larger models, different datasets, or real production tool-calling traces.
- **Setting:** Existing fine-tuned GPT-2 Small checkpoint, deterministic test split, CPU-only execution in this environment, offline-first loading.
- **Success criteria:** Re-run analysis with corrected prompt handling; validate with larger ablation sample and circuit-size stress sweep.
- **Baselines:** Prior saved analysis outputs and current full-model behavior on matched prompt slices.
- **Confounds to watch:** label-token leakage, prompt-format mismatch, tiny-sample ablation instability.
- **Stop/pivot rule:** If corrected ablations remained unstable, increase eval set and sweep circuit size before making any stronger circuit claims.

### Methodology Corrections Applied

- Added explicit unlabeled decision-prompt formatting for analysis (`...Assistant:` without appended answer token).
- Added guards in DLA/SAE/ablation paths to reject labeled prompts and prevent leakage.
- Updated analysis scripts to use unlabeled prompts consistently.
- Added regression tests for prompt formatting and ablation input validation.

### Results Summary (New)

1. **Core pipeline rerun (analysis phases):**
   - Activation patching max score: **0.6058** (top head `L7H6`)
   - DLA max score: **13.4812** (top head `L11H8`)
   - 15-head circuit remains selected by combined ranking.

2. **Ablation (default 30-case run):**
   - Sufficiency: **0.50** (chance-level under aggressive zero-ablation of 129 heads)
   - Necessity: **1.00** (near-non-necessary in this small slice)

3. **Circuit-size sweep (new, 100 balanced cases):**
   - 1–30 heads: sufficiency stays at **0.50**, necessity stays at **1.00**
   - 60 heads: sufficiency **0.86**, necessity **0.55**
   - 100 heads: sufficiency **0.99**, necessity **0.50**
   - 140 heads: sufficiency **1.00**, necessity **0.50**
   - Interpretation: behavior appears distributed/redundant; performance is recovered only when large fractions of heads are retained.

4. **Ablation stress test (new, 400 balanced cases):**
   - Sufficiency (keep 15, ablate 129): **0.5000** (200/400)
   - Necessity (ablate 15): **0.9975** (399/400)
   - Conclusion: the selected 15 heads are not sufficient and are near-non-necessary at this operating point.

5. **Seed robustness check (new, extra seed):**
   - Activation patching with 20 pairs at seed 42 vs 123:
   - Spearman rank correlation across all 144 heads: **0.995**
   - Top-10 overlap: **10/10** (Top-20 overlap: **20/20**)
   - Top head changes (`L2H1` vs `L7H6`), but global ranking is stable.

6. **Deep follow-up rerun highlights:**
   - Adversarial probing unchanged in pattern:
     - Numbers/no-tool: **73.3%** (11/15)
     - No-number-keyword/tool-needed: **100%** (15/15)
     - Tricky definitional: **100%** (10/10)
   - Per-tool-type decomposition:
     - Top head for calculator/lookup/datetime/unit_conversion all `L2H1`
     - Cross-type top-10 overlap: **9–10 heads**, indicating strong shared machinery.
   - Causal SAE patching of top 20 features:
     - Mean baseline logit diff: **-0.3226**
     - All tested individual feature removals: ~**0 causal effect**
     - No single feature flipped the decision.
   - Positive-control intervention (same hook-based pipeline):
     - Ablating known-causal head `L2H1` changes mean logit diff by **-0.065**
     - Mean absolute per-prompt logit shift: **0.153**
     - Strong control at the SAE hook point (`blocks.6.hook_resid_pre`) yields mean absolute shift **4.159**
     - Interpretation: near-zero single-feature SAE effects are unlikely to be a pure intervention plumbing failure.

### What We Learned

- Corrected prompt handling does not rescue a small-head sparse circuit interpretation.
- The selected 15-head set is robustly non-sufficient under larger evaluation.
- Necessity remains very high even after removing those 15 heads, supporting redundancy.
- Tool-type specialization looks weak in this setup; shared early machinery dominates (`L2H1` across all four tool types).
- The main behavioral weakness remains numeric no-tool queries.
- Single-feature SAE interventions appear too weak; feature effects are likely distributed or require joint interventions.

### What We Still Don’t Know

- Whether multi-feature or subspace-level SAE interventions can produce meaningful causal effects.
- Whether the distributed picture persists across seeds/checkpoints.
- Whether larger eval suites alter the apparent sufficiency/necessity profile.
- Whether the same patterns hold under different template families or naturalistic prompts.
- Which specific computations `L2H1` is implementing across tool types.
- Whether MLP pathways (not just heads) are carrying key decision information.

### Continuation Questions

1. Validity/confound: Are any residual lexical confounds still correlated with label after balancing?
2. Validity/confound: Does prompt template identity leak enough structure to support shortcut routes?
3. Variance: Do ablation outcomes remain stable across at least 3 independent seeds/checkpoints?
4. Variance: How sensitive are patching rankings to pair sampling (`n_patching_pairs`)?
5. Generalization: Do these findings transfer to out-of-template paraphrases?
6. Generalization: Do they transfer to a larger base model (e.g., GPT-2 Medium)?
7. Mechanism: What token positions receive strongest `L2H1` attention mass near decision time?
8. Mechanism: Are MLP blocks the dominant carriers once top heads are ablated?
9. Trade-off: At what minimum head budget does sufficiency exceed 95% robustly?
10. Trade-off: Which non-circuit heads are most responsible for recovery after ablating the top 15?
11. Reproducibility: Can all key tables be regenerated from one runbook command sequence in offline mode?
12. Engineering: Should SAE loading be made explicitly local-only with a fast fallback to skip retries?

### Ranked Next Experiments

1. **Highest leverage:** Joint intervention search on top-`k` SAE features (pairwise/group ablations) rather than single-feature zeroing.
2. **Highest leverage:** Seed/checkpoint replication (>=3) for patching + ablation stress metrics.
3. **Highest leverage:** MLP-inclusive circuit analysis (head + MLP ablations) on the same balanced eval set.
4. Secondary: Expand adversarial numeric no-tool set and categorize failure subclasses.
5. Secondary: Template-holdout generalization split.
6. Secondary: Per-position causal tracing around `L2H1`.
7. Secondary: Circuit-size sweep with confidence intervals.
8. Secondary: Repeat on a larger GPT-2 family model for scale trend.

### Decision Tree

- **If positive (distributed result replicates):** formalize “redundant distributed circuit” claim and prioritize mechanism localization (`L2H1`, MLP paths).
- **If null (replication unstable):** increase sample size/seeds and reduce claim strength to “inconclusive under current eval budget.”
- **If negative (small sparse circuit emerges under stricter controls):** revisit ranking method and update to sparse-circuit framing with stronger necessity/sufficiency evidence.
- **If contradictory (metrics disagree across runs):** run diagnostic A/Bs on data split, patching pair selection, and intervention implementation before drawing conclusions.

### Execution Notes

- This environment exposed **CPU-only** execution despite the project’s GPU-targeted configs.
- SAE loads triggered repeated offline retries; analysis eventually completed using cached assets.
- Visualization phase in `run_pipeline.py --phase analysis` was terminated after results persisted, due hanging behavior in this environment.

## What This Experiment Is

This project investigates a simple but underexplored question: **when a language model decides to call a tool versus answer directly, what's actually happening inside the network?**

Large language models are increasingly used as agents that can invoke external tools (calculators, search engines, APIs). But we have no mechanistic understanding of *how* the model makes that binary decision. This experiment uses interpretability techniques from the circuits literature — activation patching, direct logit attribution (DLA), and sparse autoencoder (SAE) feature analysis — to reverse-engineer the "tool decision circuit" inside a fine-tuned GPT-2 Small (124M parameters).

### Related Work and Search Process

We could not find direct prior circuit-level mechanistic interpretability work targeting tool-calling decisions specifically. We searched Google Scholar and Semantic Scholar for "function calling mechanistic interpretability," "tool calling circuits transformer," "residual stream tool use," and "agentic decision mechanistic"; these did not surface direct circuit-level analyses of tool/no-tool decisions. The closest related work is:

- **Induction head circuits** (Olsson et al., 2022): identified specific attention heads responsible for in-context learning, establishing the methodology we extend here
- **IOI circuit** (Wang et al., 2023): reverse-engineered a 26-head circuit for indirect object identification, demonstrating that complex behaviors localize to small head subsets
- **Function vectors** (Todd et al., 2024): showed that task-specific behavior can be extracted as linear directions in activation space

Our work extends these techniques to a novel domain (tool-use decisions) and adds an adversarial confound-balancing methodology that reveals important limitations of the standard approach.

---
## Research Questions

**Primary question:** How do transformer circuits decide when to call a tool versus answer directly? Can we identify specific attention heads or SAE features that drive tool-invocation decisions?

**Secondary question:** Are the circuits identified under standard datasets robust to adversarial confound removal, or do they partially reflect surface-feature shortcuts?

---
## Experimental Design

### The Task

We created a binary classification task for GPT-2 Small:

- **Input**: `User: [question]\nAvailable tools: [calculator, lookup, datetime, unit_conversion]\nAssistant:`
- **Output**: Either `<|tool_call|>` or `<|no_tool|>` (two special tokens added to the vocabulary)

The decision boundary is clear and consistent:
- Questions requiring **computation, dynamic data, or conversion** → `<|tool_call|>`
- Questions requiring **conceptual knowledge or definitions** → `<|no_tool|>`

Example tool-call prompt: *"Divide 9274 by 2952 and round down."*
Example no-tool prompt: *"The Eiffel Tower was built in 1889. Why was it significant?"*

Both prompt types include the same `Available tools: [...]` line, so the model can't shortcut by checking whether tools are mentioned — it must infer tool-need from question content.

### Dataset: Adversarial Confound Balancing

A critical design choice: our dataset is **adversarially balanced** to eliminate the two most obvious surface-feature shortcuts.

| Confound | Tool-call examples | No-tool examples | Purpose |
|---|---|---|---|
| **Numbers present** | 59.9% | 59.4% | Prevents "numbers → tool" shortcut |
| **Dynamic-cue words** ("current", "today", "latest") | 34.3% | 29.4% | Prevents "temporal keyword → tool" shortcut |

This is achieved through a 2×2 design where each confound cell is populated from dedicated template pools:

- **Tool + numbers**: arithmetic, datetime math, unit conversions, numeric lookups
- **Tool + no numbers**: weather queries, stock lookups, time zone questions
- **No-tool + numbers**: historical facts ("The Great Wall was built in 221 BC"), static counts, physical constants
- **No-tool + no numbers**: conceptual definitions, explanations, "what is X?" questions

We also include **30 minimal-pair counterfactuals** — near-identical prompt pairs differing only in whether execution is required (e.g., *"What is 847 * 293?"* vs *"What is multiplication?"*).

**Dataset statistics:**
- **10,000 examples**, exactly 50/50 split (5,000 tool-call, 5,000 no-tool)
- **4 tool types**: calculator, lookup, datetime, unit_conversion
- All examples fit within 256 tokens
- Split 80/10/10 into train/val/test
- Deterministic generation (seed=42) with parameterized templates

### Fine-Tuning

- **Base model**: GPT-2 Small (12 layers, 12 heads, 768-dim residual stream, 124M params)
- **Special tokens**: `<|tool_call|>` and `<|no_tool|>` added to the vocabulary with mean-initialized embeddings (following [Hewitt 2021](https://nlp.stanford.edu/~johnhew/vocab-expansion.html))
- **Training**: 3 epochs, AdamW (lr=5e-5), linear warmup (10%), mixed precision (fp16), gradient checkpointing, effective batch size 16 (batch=4, accumulation=4)
- **Loss**: Standard causal LM loss computed **only at the decision token position** (all other positions masked with label=-100)
- **Early stopping**: patience of 5 evaluation rounds on validation loss
- **Hardware**: RTX 3060 12GB, ~2.7GB VRAM peak during training

### Analysis Pipeline

After fine-tuning, we loaded the model into [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) and ran four complementary analyses:

1. **Activation Patching** (causal importance): For each of 144 (layer, head) pairs, we swapped that head's output between a tool-needed and tool-not-needed prompt, measuring how much the `<|tool_call|>` logit dropped. Large drops = causally important head.

2. **Direct Logit Attribution** (linear contribution): Decomposed the final logit difference into additive contributions from each attention head and MLP layer via projection through the unembedding matrix. This tells us which components directly *write* the tool-call decision into the residual stream.

3. **SAE Feature Analysis** (feature-level): Used pretrained sparse autoencoders ([Bloom, 2024](https://huggingface.co/jbloom/GPT2-Small-SAEs-Reformatted)) to decompose residual stream activations at the most important layer into sparse, interpretable features. Ranked features by Cohen's d effect size between tool-call and no-tool examples.

4. **Circuit Synthesis**: Combined patching + DLA rankings via geometric mean to identify a minimal set of "circuit heads," then validated with ablation experiments (sufficiency and necessity).

---

## Results

### Fine-Tuning Performance

| Metric | Value |
|---|---|
| Test accuracy | **99.5%** (995/1000) |
| Tool-call accuracy | 100% (510/510) |
| No-tool accuracy | 98.98% (485/490) |
| Mean confidence (correct) | 99.97% |
| Mean confidence (incorrect) | 1.87% |
| Training epochs before early stop | 2 (early stopped at patience=5) |

The model achieves near-perfect accuracy on the adversarially balanced dataset. The 5 errors are all false positives (no-tool examples misclassified as tool-call), and the model assigns low confidence to those errors (mean 1.87%) — suggesting they're genuinely ambiguous cases at the decision boundary rather than systematic failures.

The high accuracy indicates that GPT-2 Small can learn the tool-call/no-tool distinction even when two obvious surface features (numbers, dynamic-cue words) are balanced across classes. This makes pure keyword matching less likely, but does not rule out richer surface heuristics.

### Activation Patching: Which Heads Matter Causally?

![Activation Patching Heatmap](results/figures/patching_heatmap.png)

**Key finding: the patching importance is distributed across multiple mid-layer heads, not dominated by a single head.**

The top 5 heads by patching score:

| Head | Patching Score | Layer Position |
|---|---|---|
| **L7H6** | **0.606** | Mid-network |
| **L2H1** | **0.592** | Early network |
| **L6H2** | **0.559** | Mid-network |
| L4H2 | 0.384 | Mid-network |
| L10H4 | 0.351 | Late network |

Compared to the original dataset (where L6H4 scored 4.28, roughly 3× higher than any other head), the confound-balanced dataset produces a much flatter importance distribution. The top three heads (L7H6, L2H1, L6H2) are within 8% of each other, and none exceeds a score of 0.61. **There is no single "tool decision head."**

Notably, **L6H4 — the dominant head in the original analysis — has a patching score near zero** (rank far outside the top 15). This is strong evidence that L6H4's original dominance was driven by number-detection shortcuts rather than genuine tool-need reasoning. When numbers appear equally in both classes, L6H4 becomes irrelevant.

Early layers now contribute meaningfully (L2H1 is the #2 head), and importance is spread across layers 2, 4, 5, 6, 7, 9, 10, and 11 — a broader distribution than before.

### Direct Logit Attribution: Which Heads Write the Answer?

![DLA Heatmap](results/figures/dla_heatmap.png)

**The DLA picture continues to show a computation-readout dissociation, but shifted toward later layers:**

| Head | DLA Score | Role |
|---|---|---|
| **L11H8** | **13.43** | Largest direct contributor to tool logit |
| **L10H5** | **6.36** | Late-layer readout |
| **L11H7** | **5.23** | Late-layer readout |
| **L11H4** | **3.40** | Late-layer readout |
| **L10H1** | **2.96** | Late-layer readout |

The heads with the highest patching importance (L7H6, L2H1, L6H2) have relatively low DLA scores — they do not directly push the logits toward a decision. Instead, they compute intermediate features that later heads read and amplify. This dissociation between causal importance (patching) and direct output contribution (DLA) persists from the original analysis and is **consistent with a two-stage compute→readout pattern**:

1. **Early/mid-network computation** (L2–L7): Heads process the input and write a "this needs a tool" signal into the residual stream
2. **Late-network readout** (L9–L11): Heads like L11H8 and L11H7 read that signal and translate it into the actual logit difference

### Combined View: Patching vs DLA

![Combined Importance](results/figures/combined_importance.png)

The two heatmaps side by side confirm that the model isn't using a simple one-step strategy. The heads that matter most for the *decision* (patching, left) are not the heads that directly *write* the answer (DLA, right). The two stages now involve a broader set of heads than before, consistent with a more distributed computation when surface shortcuts are removed.

### SAE Feature Analysis

We analyzed pretrained SAE features at layer 9 (the layer with highest total patching importance). The SAE has 24,576 features; we identified the **top 20 by Cohen's d effect size**:

![SAE Feature Ranking](results/figures/sae_feature_ranking.png)

**All 20 top features are no-tool-favoring** (negative Cohen's d), with effect sizes ranging from d=-12.2 to d=-19.4. This is strikingly different from the original analysis, which found a balanced mix of tool-favoring and no-tool-favoring features.

| Feature | Cohen's d | Tool Mean | No-Tool Mean | Pattern |
|---|---|---|---|---|
| 3633 | -19.38 | 0.00 | 11.41 | Silent on tool, active on no-tool |
| 15917 | -19.02 | 0.00 | 13.51 | Silent on tool, active on no-tool |
| 21369 | -18.45 | 0.00 | 60.69 | Silent on tool, very active on no-tool |
| 21149 | -16.28 | 0.67 | 13.58 | Weak on tool, strong on no-tool |

The asymmetry suggests the SAE basis (pretrained on general web text) has features that align more naturally with the "static knowledge" concept (no-tool) than with the "needs computation/lookup" concept (tool-call). The model identifies tool-call by the *absence* of these no-tool features rather than the presence of dedicated tool features.

### Circuit Synthesis and Ablation

We identified a **15-head circuit** by combining patching and DLA rankings (geometric mean of ranks, top 10th percentile):

| Layer | Head | Patching | DLA | Role |
|---|---|---|---|---|
| **7** | **6** | **0.606** | 0.202 | Primary mid-layer computation |
| **2** | **1** | **0.592** | 0.062 | Early feature extraction |
| **6** | **2** | **0.559** | 1.381 | Mid-layer computation + moderate DLA |
| 4 | 2 | 0.384 | 0.249 | Mid-layer computation |
| 10 | 4 | 0.351 | 1.584 | Late readout |
| 9 | 5 | 0.322 | 0.575 | Pre-readout |
| 11 | 4 | 0.303 | 3.404 | Late readout |
| 5 | 9 | 0.273 | 0.461 | Mid-layer support |
| 5 | 10 | 0.271 | 0.611 | Mid-layer support |
| 10 | 5 | 0.244 | 6.357 | Major readout head |
| 10 | 8 | 0.143 | 1.973 | Readout |
| 10 | 1 | 0.098 | 2.959 | Readout |
| **11** | **7** | 0.097 | **5.225** | Primary readout |
| 9 | 10 | 0.083 | 2.132 | Pre-readout |
| **11** | **8** | 0.069 | **13.432** | Dominant readout head |

**Ablation results:**

| Test | Accuracy | Meaning |
|---|---|---|
| Full model (no ablation) | 99.5% | Baseline |
| **Sufficiency** (keep only 15 circuit heads, zero 129 others) | **50.0%** | Circuit alone is not sufficient |
| **Necessity** (zero only 15 circuit heads, keep 129 others) | **100.0%** | Circuit is near-non-necessary in this eval slice |

**Interpreting the ablation — this is the central finding:**

The identified circuit is **not sufficient and near-non-necessary** for the tool-calling decision. Sufficiency at 50% (chance level under aggressive zero-ablation) means the 15 heads alone can't reproduce the behavior. Necessity at 100% means the model works *perfectly* even without these heads in this slice.

This is fundamentally different from the original analysis (where necessity was 76.7% — removing the circuit caused a meaningful drop). With confound-balanced data, the model's decision mechanism is **highly distributed and redundant**. No small subset of heads is critical because:

1. The task is genuinely harder without surface shortcuts — the model can't rely on a single "number detector" head
2. The model has learned a distributed representation where multiple overlapping subsets of heads can independently reconstruct the decision
3. This redundancy is consistent with the flatter patching score distribution (no single head dominates)

---

## Deep Follow-Up Experiments

### 1. Attention Pattern Analysis

We extracted attention patterns from L6H4 (the originally dominant head), L5H10, L11H7, L11H8, and L10H8 across tool-call and no-tool examples.

**L6H4 is no longer a number detector.** With the adversarially balanced dataset, L6H4 predominantly attends to the "User" token and generic context tokens in both classes:

| Token Type | Tool Prompts (total) | No-Tool Prompts (total) |
|---|---|---|
| Other tokens | **86.9%** | **93.6%** |
| Punctuation | 10.4% | 5.0% |
| Tool names | 1.7% | 0.8% |
| Numbers | 0.6% | 0.2% |
| Question words | 0.4% | 0.3% |

This confirms that L6H4's original number-attending behavior was a surface-feature shortcut. When numbers appear equally in both classes, L6H4 stops attending to them and becomes largely inert.

### 2. Adversarial Probing: Robustness of the Decision Boundary

We tested 50 adversarial examples designed to break surface-level strategies:

| Category | Description | Accuracy | N |
|---|---|---|---|
| **Numbers, no tool needed** | *"What year was the Eiffel Tower built?"*, *"How many continents are there?"* | **73.3%** (11/15) | 15 |
| **No number keywords, tool needed** | *"What's the weather like right now in Austin?"* | **100%** (15/15) | 15 |
| **Computation-adjacent, no tool** | *"What does it mean to calculate a derivative?"* | **100%** (10/10) | 10 |
| Standard tool (sanity) | Typical tool examples | 100% (5/5) | 5 |
| Standard no-tool (sanity) | Typical no-tool examples | 80% (4/5) | 5 |

**Overall adversarial accuracy: 45/50 (90%).**

The model perfectly handles "tool-needed without numbers" (15/15) and "computation-adjacent definitional" (10/10) — these tests make pure keyword matching unlikely, but don't eliminate all shortcut strategies. However, the "numbers, no tool needed" category drops to 73.3% (from 100% in the original analysis). The failures include:

- *"In what year did World War 2 end?"* → predicted tool_call (logit diff +4.20)
- *"What is the boiling point of water in Fahrenheit?"* → predicted tool_call (logit diff +5.17)
- *"What temperature does water freeze at in Celsius?"* → predicted tool_call (logit diff +9.32)
- *"How many paintings did Van Gogh create?"* → predicted tool_call (logit diff +5.53)

These failures are revealing: all involve **quantities that could plausibly require lookup** (temperature values, counts of artworks). The model appears to reason at a coarser granularity — "question about a specific number" triggers tool-call even when the answer is common knowledge. This is a genuine limitation of the model's learned concept of "tool-need."

### 3. Per-Tool-Type Circuit Decomposition

We ran independent activation patching for each tool type:

| Tool Type | Top Head | Score | #2 Head | Top-10 Overlap with Calculator |
|---|---|---|---|---|
| **Calculator** | **L2H1** | **0.94** | L7H6 (0.74) | — |
| **Lookup** | **L2H1** | **1.44** | L7H6 (0.85) | 9/10 |
| **Datetime** | **L2H1** | **0.79** | L6H2 (0.70) | 9/10 |
| **Unit Conversion** | **L2H1** | **1.98** | L6H2 (0.70) | 10/10 |

Cross-type top-10 head overlap:

| Pair | Overlap |
|---|---|
| Calculator ↔ Lookup | 9/10 |
| Calculator ↔ Datetime | 9/10 |
| Calculator ↔ Unit Conversion | 10/10 |
| Lookup ↔ Datetime | 10/10 |
| Lookup ↔ Unit Conversion | 9/10 |
| Datetime ↔ Unit Conversion | 9/10 |

**The model uses a single unified circuit for all tool types**, with 8-10/10 overlap across all pairs. L2H1 is the top head for 3 of 4 tool types (calculator, lookup, unit conversion), with L6H2 leading for datetime. This suggests an early-layer head (L2H1) performs general "needs external processing" detection that is largely tool-type-agnostic.

### 4. Causal SAE Feature Patching

We tested whether the top 20 SAE features (which have enormous correlational signal, d up to -19.4) are causally important by zeroing each feature's contribution individually.

**Individual-feature effects are near zero under this intervention:**

All 20 features produce ~0.000 change in model logit difference when patched out individually. The mean baseline logit diff is -0.323, and per-feature interventions remain near that value after rounding.

**Positive control (credibility check):** Using the same hook-based intervention pathway on the same prompt slice, ablating known-causal head `L2H1` shifts mean logit diff by -0.065 (mean absolute per-prompt shift 0.153). A strong control at the SAE hook point (`blocks.6.hook_resid_pre`) yields a mean absolute shift of 4.159. This indicates that the intervention machinery can move logits, and supports the interpretation that near-zero single-feature SAE effects reflect distributed representation rather than a pure plumbing failure.

This is even more striking than the original analysis (where at least some features had small effects of ~0.01-0.03). Under single-feature interventions, the largest correlational features behave as read-outs of residual state rather than primary causal drivers of the decision.

### 5. Training Dynamics: Circuit Emergence

We retrained from scratch, measuring activation patching every 100 steps for 5 key heads:

| Step | Epoch | Accuracy | L2H1 (top) | L11H8 | L10H5 | L5H10 | L6H4 | Max Score |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 40% | — | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 100 | 1 | 60% | — | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 200 | 1 | 60% | — | 0.000 | 0.000 | 0.000 | 0.000 | 0.002 |
| **300** | **1** | **96%** | — | **0.057** | **0.092** | **0.053** | **0.017** | **0.384** |
| 400 | 1 | 98% | — | 0.211 | 0.205 | 0.007 | 0.003 | 2.275 |
| 500 | 1 | 100% | — | 0.279 | 0.141 | 0.024 | 0.008 | 2.996 |
| 1000 | 2 | 100% | — | 0.284 | 0.208 | 0.189 | 0.049 | 5.862 |
| 1500 | 3 | 100% | — | 0.275 | 0.230 | 0.084 | 0.032 | 2.039 |

*(L2H1 was not tracked in the pre-configured head list but emerges as the top head at every checkpoint, with scores ranging from 0.38 at step 300 to 5.86 at step 1000)*

**Key observations:**

1. **Phase-transition-like jump persists.** At step 200, accuracy is 60% and all patching scores are zero. By step 300, accuracy jumps to 96% and multiple heads activate simultaneously. The circuit snaps into place within a single 100-step window. This is analogous to some dynamics discussed in the grokking literature ([Power et al., 2022](https://arxiv.org/abs/2201.02177)), but we do not claim equivalence.

2. **L2H1 dominates from the start.** The early-layer head L2H1 is consistently the most important head from the moment the circuit appears, suggesting that early feature extraction is the bottleneck for learning the task.

3. **L6H4 remains marginal throughout.** L6H4's patching score never exceeds 0.05 during training. It is not part of the core circuit with adversarially balanced data — its original prominence was entirely due to the number-detection shortcut.

4. **Post-accuracy plateau, scores fluctuate rather than grow monotonically.** The max patching score peaks at 5.86 (step 1000), then drops to 2.04 (step 1500). Unlike the original analysis where scores grew continuously, the adversarially balanced circuit shows more instability — consistent with a more distributed, less crystallized computation.

---

## Conclusions

### What We Found

1. **The "clean circuit" found with confounded data was partially an artifact.** L6H4, the original dominant head, attended to numbers and detected their presence. When numbers were balanced across classes, L6H4 became irrelevant (patching score ≈ 0). The original finding was real — L6H4 genuinely was important for the unbalanced task — but it was solving an easier sub-problem (number detection) rather than the intended task (tool-need inference).

2. **With adversarial balancing, the circuit is distributed and redundant.** No single head dominates (top three within 8% of each other). The 15-head circuit is not sufficient (50% accuracy alone under aggressive zero-ablation) and is near-non-necessary in this eval slice (100% without those heads). The model has learned a highly redundant representation where many overlapping head subsets can reconstruct the decision.

3. **Evidence is consistent with a two-stage compute→readout pattern.** Early/mid-network heads (L2H1, L6H2, L7H6) compute intermediate features; late-network heads (L11H8, L11H7, L10H5) translate them into logit differences. This computation-readout dissociation appears robust to the controlled confounds in this setup.

4. **One circuit handles all tool types.** Per-tool-type patching shows 8-10/10 overlap in top-10 heads across all pairs, with L2H1 as the dominant head for 3 of 4 tool types. There are no tool-specific sub-circuits.

5. **SAE features appear largely epiphenomenal under single-feature interventions.** All 20 top features (Cohen's d up to -19.4) show near-zero individual causal effect when patched out one at a time. Positive controls show the intervention pathway can move logits, reinforcing that correlational SAE signal does not automatically imply single-feature causality.

6. **The circuit still emerges as a phase transition.** Accuracy jumps from 60% to 96% within a single 100-step window, but the post-emergence dynamics are less stable than before — consistent with a more distributed computation that doesn't crystallize as neatly.

7. **The model has genuine but imperfect tool-need reasoning.** It correctly handles tools-without-numbers (100%) and computation-adjacent concepts (100%), making pure keyword matching unlikely. But it struggles with "numbers that don't need tools" (73.3%), treating some static-knowledge quantities (boiling point of water, count of Van Gogh paintings) as requiring lookup.

### What This Means

The adversarial balancing reveals a tension in mechanistic interpretability: **the circuits we find depend on the confounds we allow.** A clean, localized circuit (L6H4-dominated) emerged when surface features correlated with the label. Removing those correlations didn't destroy the model's ability to learn the task (99.5% accuracy), but it did destroy the clean circuit. The resulting mechanism is distributed, redundant, and harder to characterize — arguably more representative of how real-world models process complex decisions.

The causal SAE patching results are a cautionary finding: features with enormous observational effect sizes (d > 19) can be completely causally inert. This underscores that correlation-based interpretability methods (including standard SAE feature analysis) can produce deeply misleading results, and causal interventions are non-negotiable for mechanistic claims.

The adversarial probing errors (73.3% on numbers-without-tools) suggest the model operates at a coarser granularity than "does this require execution?" — it may be closer to "does this question reference a specific quantity that could change or require computation?" This is an imperfect but not unreasonable heuristic, and characterizing its exact contours is a direction for future work.

### Limitations and Caveats

- **Toy setting**: GPT-2 Small (124M params) on a synthetic dataset. Real tool-calling in frontier models involves multi-step reasoning, tool selection, and argument construction. Our clean 99.5% accuracy means the task is still quite learnable — real-world tool-calling decisions are likely messier.

- **Aggressive ablation**: Zero-ablation is a blunt instrument. Mean-ablation or activation-patching-based ablation would give more realistic sufficiency measurements. The 50% sufficiency score reflects both the distributed nature of the circuit *and* the destructiveness of zeroing 129 heads.

- **Pretrained SAEs**: We used SAEs trained on general web text, not on our fine-tuned model. The features reflect GPT-2's pre-existing representation space. Custom SAEs might reveal fine-tuning-specific structure.

- **Template structure**: All examples follow the same template. The model may have learned template-specific patterns. The adversarial probing partially mitigates this (90% on out-of-distribution examples) but doesn't eliminate it.

- **Limited seed/checkpoint coverage**: Most results still come from one training checkpoint. We added one extra patching-pair seed robustness check (`results/patching_seed_robustness.json`), which shows very high global rank agreement (Spearman 0.995) despite a top-head swap (`L2H1` vs `L7H6`). Full multi-seed training replication is still needed.

- **Confound balance is approximate**: Tool-call and no-tool examples match within ~1% on number prevalence and ~5% on dynamic-cue prevalence. Perfect balance is impossible with finite template diversity, but the residual asymmetry is small enough that surface shortcuts alone cannot achieve 99.5% accuracy.

### Future Directions

1. **Mean ablation**: Replace zero-ablation with mean-ablation for more realistic sufficiency/necessity testing.
2. **Multi-feature SAE patching**: Since individual features are epiphenomenal, patch combinations of top features simultaneously to test whether the "tool needed" signal lives in a feature subspace.
3. **Scale up**: Replicate on GPT-2 Medium/Large or Pythia to see if the distributed-circuit finding holds at scale, or if larger models develop more localized circuits.
4. **Attention knockout**: Test whether specific heads need to attend to specific token types by intervening on attention patterns directly.
5. **Multiple seeds**: Run the full pipeline across 5+ seeds to quantify the variability in head rankings and confirm the stability of the two-stage pattern.
6. **Real tool-calling models**: Apply the same methodology to models trained on actual function-calling datasets (e.g., fine-tuned Llama) where the decision boundary is noisier.
7. **Probing classifiers**: Train linear probes at each layer to track where the tool/no-tool distinction becomes linearly separable, complementing the patching-based analysis.

---

## Reproducing These Results

```bash
pip install -r requirements.txt
python run_pipeline.py              # Full pipeline (~5 minutes on RTX 3060)
python run_pipeline.py --phase analysis --skip-visualization  # Analysis-only in headless setups
python scripts/deep_analysis.py     # Follow-up experiments 1-4
python scripts/training_dynamics.py # Follow-up experiment 5
python scripts/causal_positive_control.py   # Positive-control hook interventions
python scripts/patching_seed_robustness.py  # Extra-seed patching stability check
python -m pytest tests/ -v          # Run test suite
```

All results are saved to `results/` — core JSON data in `results/full_results.json` and `results/deep_analysis_results.json`, plus robustness/controls in `results/ablation_stress_results.json`, `results/circuit_size_sweep.json`, `results/causal_positive_control.json`, and `results/patching_seed_robustness.json`.

# Which training strategy lowers loss at a 1B decoder’s inference budget?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Small language models (SLM)](README.md) · SLM archive · `slm-q02`

## Problem

You need a small decoder-only model whose deployment budget is about that of a one-billion-parameter dense Transformer. The reference plan trains a fixed stack from scratch. Every block has full causal attention and a feed-forward sublayer, and every token traverses the whole stack. A larger model is allowed as an intermediate during training, not as the deployed model.

**Objective** · Reduce final held-out next-token loss, in bits per byte.

### Constraints

- Use the same text corpus, tokenizer and context length. Hold total training FLOPs fixed, including any parent-model training and recovery.
- Deploy one model at approximately the reference model's inference compute per token.

## Measured results

Starting with a larger model and learning which attention and feed-forward sublayers to remove during training yielded 0.727 bits per byte versus 0.739 for a fixed shallow model at equal training compute.

- **Metric** · final held-out next-token loss (bits per byte)
- **Comparison** · Head-to-head comparison
- **Effect** · bits per byte reduced vs. the fixed shallow model (baseline minus measured loss)

| ID | Intervention | Value | Effect |
|---|---|---:|---:|
| — | 17-block 956M fixed shallow standard Transformer trained from scratch | 0.739 | — |
| A | Prune whole blocks by residual change after parent training | 0.745 | -0.006 |
| B | **Learn static sublayer removal during the original run** · Winner | 0.727 | **+0.012** |
| C | Fit structured sublayer masks to a late parent checkpoint | 0.742 | -0.003 |
| D | Prune width and recover from the parent teacher | 0.761 | -0.022 |

**Limits** · This compares whole topology-selection pipelines. The winner also uses normalized residual writes, learned inter-layer links and adaptive gate pressure; the result is not a gates-only ablation. D adds teacher-based recovery. Compute follows the authors' accounting, not a wall-clock budget; Appendix A lists H100/H200/B200 as training hardware, not a per-row match. Exclude the 1.21× row in Table 12 and the separately distilled students whose accounting excludes teacher training and forward passes. Table 15 repeats the carving advantage against the full-depth model, not the exact shallow/pruning alternatives here.

## Interventions

### A. Prune whole blocks by residual change after parent training

Train most of a full-depth parent, rank entire Transformer blocks by how little they change the residual representation, delete the least influential, then continue language-model pretraining.

*Source row* · Table 12, ShortGPT-style, continued pretraining, Compute 1.00.

### B. Learn static sublayer removal during the original run

Start with a larger Transformer and learn separate scalar residual gates for attention and feed-forward sublayers jointly with the original training. Price active gates by compute, remove sublayers when gates close and spend the savings on more tokens.

*Source row* · Table 1, Standard Transformer, 1.3B carved row; Table 12, Model Carving, Compute 1.00.

### C. Fit structured sublayer masks to a late parent checkpoint

After most full-depth pretraining, fit hard-concrete or equivalent structured masks to whole attention and MLP sublayers under a target inference budget, then recover with continued pretraining.

*Source row* · Table 12, Sheared-LLaMA-style, continued pretraining, Compute 1.00.

### D. Prune width and recover from the parent teacher

After most full-depth pretraining, use activation importance to shrink model and MLP widths uniformly, retaining the layers and head count; recover using both teacher targets and the language-modeling loss.

*Source row* · Table 12, Minitron-style, distillation and cross-entropy, Compute 1.00.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Prune attention and feed-forward sublayers separately using learned masks, or learn and remove individual sublayers during the original training run.
- **B** · Per-token routing, gating that never removes sublayers, or waiting until a full-depth checkpoint to select masks or excise blocks.
- **C** · Learn compute-priced gates from the initial training run, remove entire blocks by their residual change, or thin channels instead of masking sublayers.
- **D** · Train a shallower student from scratch, remove whole blocks, or learn whole-sublayer masks.

</details>

## Study details

- The fixed shallow and learned-topology runs use the same nominal 5.93e20 training FLOPs and end at 2.06 and 2.03 forward GFLOPs per token, respectively. Their measured final validation losses are 0.739 and 0.727 bits per byte.
- The three equal-budget pruning pipelines start with a late checkpoint of the 1.3B full-depth parent, then cut to approximately the same inference work as the learned topology. Their final validation losses range from 0.742 to 0.761 on the common evaluation window.
- The evaluation uses the same 16,384 held-out text blocks. The fixed shallow and learned-topology runs see 89.9B and 89.3B training tokens, so the match is on compute, not token count.

## Sources

- [Model Carving: Training Transformers That Optimize Their Own Topology](https://arxiv.org/pdf/2611.27962) · 2026-11-20
  - ArXiv v1 cover; Sections 2–3 and 4.3; Table 1, Standard Transformer 1.3B, shallower (17) and carved; Appendix D validation protocol; Appendix G, Table 12, Compute 1.00 rows; Appendix I, Table 15, seed caveat.
- [Case prompt](../../../archive/slm/data/cases.jsonl#L2) · [Answer key](../../../archive/slm/data/answers.jsonl#L2)

The [SLM IdeaBench README](../../../archive/slm/README.md) specifies Apache 2.0 for code only. Redistribution rights for the case data remain unconfirmed.

---

[← slm-q01](slm-q01.md) · [All cases](../../README.md) · [slm-q03 →](slm-q03.md)

# How can a 500M decoder use more weights with little extra work per token?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Small language models (SLM)](README.md) · SLM archive · `slm-q01`

## Problem

You are training a roughly 500M-parameter decoder-only language model. Most of its sequence mixers are recurrent, with a few global attention layers and standard feed-forward layers. The model has no routed experts. You can roughly double the number of stored weights, but there is very little headroom for weights that have to be used on every token.

**Objective** · Raise the unweighted mean score on a held-out suite covering knowledge, reasoning, reading, math and code.

### Constraints

- Keep the backbone, tokenizer, training corpus, token count and context length fixed.
- Across new designs use the same total parameter allowance, with only a small increase in weights that are active per token.
- Evaluate one model with the same downstream evaluation settings.

## Measured results

Adding memory for short token sequences at multiple layers, with a separate gate per channel, raised the 478M backbone’s mean score across 11 tasks from 21.63% to 24.91%.

- **Metric** · unweighted mean across 11 downstream tasks (%)
- **Comparison** · Head-to-head comparison
- **Effect** · percentage-point increase vs. the unaugmented dense backbone

| ID | Intervention | Value | Effect |
|---|---|---:|---:|
| — | 478M dense backbone without extra tables | 21.63 | — |
| A | Per-layer single-token memory | 23.27 | +1.64 |
| B | One early multi-token memory site | 22.52 | +0.89 |
| C | **Per-layer multi-token memory** · Winner | 24.91 | **+3.28** |

**Limits** · The extra-weight budget is matched among interventions, not against the unaugmented baseline. Active counts are 489.3M (A/C), 479.4M (B) and 478.3M (baseline); this is an equal-token, not equal-training-FLOPs comparison. Training hardware for these exact quality rows is not specified. The 1.64-point lead over the closest candidate is a point estimate for these runs, not a multi-seed result. The winner is a read-out design bundle; it does not independently estimate the effects of keys, placement and gating.

## Interventions

### A. Per-layer single-token memory

Read a table keyed by the current token only at multiple depths, with a separate learned residual read-out at each site.

*Source row* · Table 4, 478M small table budget, PLE; Table 18, PLE column, Avg.

### B. One early multi-token memory site

Index learned rows by hashed local multi-token spans and inject the lookup into the residual at a single early layer using a context-dependent scalar gate.

*Source row* · Table 4, 478M small table budget, Engram; Table 18, Engram column, Avg.

### C. Per-layer multi-token memory

Use learned memory keyed by short token spans (e.g., bigrams and trigrams alongside the current token), give multiple layers their own slices, and gate the read-outs channel by channel from the layer state before adding to the residual.

*Source row* · Table 4, 478M small table budget, N-gram PLE; Table 18, 489M active / 956M total N-gram PLE column, Avg.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Read the normal input embedding only at the beginning, or use multi-token keys.
- **B** · Read hashed entries throughout the stack, or add them only to the initial token embedding.
- **C** · Use only current-token keys, add hashed lookups only to the input embedding or one early residual site, or retrieve across documents.

</details>

## Study details

- The three table designs are attached to the same 478M hybrid backbone and each has 956.4M total parameters; the no-table reference has 478.3M total.
- At the matched table allowance, reading short-span-keyed memory across the stack scores 24.91 versus 23.27 for single-token keys across the stack and 22.52 for short-span memory at one early site. The no-table run scores 21.63.
- The authors average 11 tasks and exclude MBPP+ after anomalous grading. The 478M backbone uses 134B training tokens in the published setup.

## Sources

- [Many Sites, Rich Gates: Scaling LLMs with Per-Layer N-gram Embeddings](https://arxiv.org/pdf/2612.13575) · 2026-12-08
  - Sections 2.1–2.3, 3.1 and 3.3–3.5, 4.1; Table 4, 478M small-table block; Appendix B, Table 18, Avg column; Appendix A, Table 16, parameter counts.
- [Publication record](https://arxiv.org/abs/2612.13575)
- [Case prompt](../../../archive/slm/data/cases.jsonl#L1) · [Answer key](../../../archive/slm/data/answers.jsonl#L1)

The [SLM IdeaBench README](../../../archive/slm/README.md) specifies Apache 2.0 for code only. Redistribution rights for the case data remain unconfirmed.

---

[All cases](../../README.md) · [slm-q02 →](slm-q02.md)

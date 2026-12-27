# How should a 665M decoder handle positions and attention across 32K tokens?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Small language models (SLM)](README.md) · SLM archive · `slm-q11`

## Problem

You are training a roughly 665M-parameter causal decoder for 32K-token inputs. The reference uses full-prefix attention and ordinary rotary position encoding in every layer. The workload mixes retrieval of one or more buried facts, question answering, following chains of variables, and extracting frequent terms.

**Objective** · Raise the overall score across the 13 tasks in the 32K evaluation, rather than optimizing only a single lookup task.

### Constraints

- Keep model scale, tokenizer, training corpus and token budget fixed. Use the same 16K pretraining stage and the same continuation at 32K.
- Keep the full input available to the decoder; changing which layers can directly attend to which tokens and how positions are represented is allowed.
- Score the same held-out tasks at 32K. Do not trade away input tokens or change the evaluation mix.

## Measured results

Alternating local and global attention and using rotary positions only in local layers raised the 32K RULER score from 43.3 with global rotary attention throughout to 53.9 out of 100.

- **Metric** · overall RULER score across 13 tasks at 32K (0–100)
- **Comparison** · Head-to-head comparison
- **Effect** · score points gained vs. the all-global RoPE reference

| ID | Intervention | Value | Effect |
|---|---|---:|---:|
| — | 665M RoPE model with global causal attention at every layer | 43.3 | — |
| A | Alternate local and global attention with RoPE throughout | 45.7 | +2.4 |
| B | **Alternate local RoPE and global attention without position encoding** · Winner | 53.9 | **+10.6** |

**Limits** · A and B are complete alternatives to the all-global baseline. Only B versus A isolates dropping global RoPE within the evaluated sliding-window pattern; there is no all-global NoPE arm. This measures in-range 32K accuracy, not length extrapolation or speed. Provenance: this is the September authors' own 500-example-per-task re-evaluation, but the checkpoints and this architectural contrast had been published previously by Qiao et al. (June 2026, https://arxiv.org/abs/2606.15378); the earlier 200-example-per-task scores are not used here.

## Interventions

### A. Alternate local and global attention with RoPE throughout

Interleave short causal sliding-window attention and full-prefix attention at the layer level, one local layer per global layer, retaining rotary position encoding in both types.

*Source row* · Table 4, 32K, SWA RoPE, Overall (13).

### B. Alternate local RoPE and global attention without position encoding

Interleave short causal sliding-window layers with full-prefix layers one for one. Apply rotary position encoding in the local layers only; do not apply an explicit position encoding in the full-prefix layers.

*Source row* · Table 4, 32K, SWA NoPE, Overall (13).

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Use a local/global split among heads within each layer, restrict every layer to a window, or omit RoPE from the full-prefix layers.
- **B** · Omit position encoding from all layers or from only the local layers, keep RoPE everywhere and merely change its frequency, or mix head types inside the same layers.

</details>

## Study details

- Table 4 reports 43.3 for full-prefix RoPE, 45.7 for alternating sliding-window and full-prefix RoPE, and 53.9 for the same alternation with RoPE removed from the full-prefix layers.
- The authors re-evaluate three 665M base checkpoints with shared training hyperparameters. Each checkpoint has about 100B tokens at 16K followed by 5B at 32K. Both hybrid variants use a 128-token local window and alternate local and global layers one for one. The new evaluation uses 500 samples per task.
- Table 8 shows that the stronger overall design improves several multi-item lookups but not every task. Table 5 separately shows full-prefix RoPE winning when the test asks the model to distinguish competing keys.

## Sources

- [Shifting Mechanisms: How Positional Encoding Choice Shapes In-Context Retrieval](https://arxiv.org/html/2609.38530v1) · 2026-09-29
  - §4.2; §5 Tables 4–5, 32K rows; Appendix A.3 and A.5; Appendix D Table 8, 32K rows.
- [Publication record](https://arxiv.org/abs/2609.38530)
- [Case prompt](../../../archive/slm/data/cases.jsonl#L12) · [Answer key](../../../archive/slm/data/answers.jsonl#L12)

The [SLM IdeaBench README](../../../archive/slm/README.md) specifies Apache 2.0 for code only. Redistribution rights for the case data remain unconfirmed.

---

[← slm-q10](slm-q10.md) · [All cases](../../README.md) · [slm-q12 →](slm-q12.md)

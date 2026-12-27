# How can grouped-query attention improve accuracy with just two KV heads?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Small language models (SLM)](README.md) · SLM archive · `slm-q05`

## Problem

You are training a roughly 1.7B dense decoder that uses grouped-query causal attention with eight independently projected query heads and two key/value heads. The KV cache is already capped at two heads per layer. You can change how attention queries or outputs are parameterized but must preserve the compressed head budget.

**Objective** · Improve mean zero-shot accuracy on eight standard multiple-choice tasks.

### Constraints

- Keep the rest of the dense decoder fixed and use the same 50B-token pretraining budget, corpus and 4K training sequence length.
- Keep eight independently learned base query projections and two KV heads per layer during training. Do not add extra cached states or switch to a different kind of sequence mixer.

## Measured results

Expanding queries per group and mixing attention outputs across heads raised mean zero-shot accuracy from 52.38% to 54.50% across eight tasks. Both designs used two KV heads.

- **Metric** · mean zero-shot accuracy across eight multiple-choice tasks (%)
- **Comparison** · Head-to-head comparison
- **Effect** · percentage-point increase vs. the compressed 8-query/2-KV GQA baseline without added mixing

| ID | Intervention | Value | Effect |
|---|---|---:|---:|
| — | 1.7B dense decoder, GQA 8-2-2, with no query or output mixing | 52.38 | — |
| A | Group-specific linear query expansion alone | 53.31 | +0.93 |
| B | **Group-specific query expansion and low-rank linear output mixing** · Winner | 54.5 | **+2.12** |
| C | Low-rank linear output mixing alone | 53.95 | +1.57 |

**Limits** · Effects use the compressed no-mix baseline in Table 2, not Table 4's printed deltas to GQA-8. The joint method changes the effective query expansion and adds train-time parameters and work, so this is matched physical head count, KV-head budget and pretraining tokens, not exact FLOP or parameter matching. No per-arm hardware or multi-seed results are given for these exact 1.7B ablations; the repeated study in Appendix B concerns a different size and comparison. No long-context quality or speed claim is used.

## Interventions

### A. Group-specific linear query expansion alone

Reuse all eight base query projections across the two KV groups and apply a distinct learned near-identity linear transform for each group to generate its virtual queries before rotary encoding. Leave outputs to the ordinary head concatenation and output projection.

*Source row* · Table 4, Component @ 1.7B, Premix only, Avg.

### B. Group-specific query expansion and low-rank linear output mixing

Reuse the eight base query projections in each of the two KV groups with a learned, near-identity linear transform specific to the group, before RoPE. After attention and before the output projection, add a low-rank linear residual that mixes the resulting heads along the head axis (rank four in the tested model).

*Source row* · Table 4, Component @ 1.7B, VHA, Avg; repeated in Table 2, VHA 8-2-2, Avg.

### C. Low-rank linear output mixing alone

Apply only an identity-plus-low-rank linear transform across the attention output heads before concatenation and output projection; use no learned per-KV-group query transform before attention.

*Source row* · Table 4, Component @ 1.7B, Postmix only, Avg.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Add cross-head output mixing, apply the reparameterization to keys or values, or learn sixteen independent query projections directly.
- **B** · Implement only one of the two mixing sites, mix attention probabilities instead of head outputs, add SiLU or another nonlinear gate to either mix, or increase the number of cached KV heads.
- **C** · Mix query heads before scoring, mix softmax probabilities rather than attention outputs, or combine output mixing with group-specific query transforms.

</details>

## Study details

- The unmixed GQA 8-2-2 reference scores 52.38 in Table 2. In the 1.7B component block of Table 4, the query transform alone scores 53.31, the output transform alone 53.95, and both together 54.50; the joint result is repeated in Table 2.
- These are the dense models' standard pretraining comparisons: 50B FineWeb-Edu tokens at 4K sequence length, BF16, and eight zero-shot accuracy tasks. The compared shapes use eight physical query projections and two KV heads; the paired linear design generates sixteen virtual queries without adding KV heads.
- The full-size GQA 16-8-8 row (54.09) is a wider-cache reference, not this case's common baseline.

## Sources

- [Virtual Head Attention](https://arxiv.org/pdf/2610.17959) · 2026-10-13
  - §§3.2–3.4, 4.1 and 4.4; Table 2, GQA 8-2-2 row, Avg; Table 4, Component @ 1.7B, Premix only / Postmix only / VHA rows, Avg; §5 for query placement and Appendix D, Table 12 and eight-task evaluation protocol.
- [Publication record](https://arxiv.org/abs/2610.17959v1)
- [Case prompt](../../../archive/slm/data/cases.jsonl#L6) · [Answer key](../../../archive/slm/data/answers.jsonl#L6)

The [SLM IdeaBench README](../../../archive/slm/README.md) specifies Apache 2.0 for code only. Redistribution rights for the case data remain unconfirmed.

---

[← slm-q04](slm-q04.md) · [All cases](../../README.md) · [slm-q06 →](slm-q06.md)

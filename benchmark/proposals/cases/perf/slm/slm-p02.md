# How can one H100 train a two-pass decoder with a shared core faster?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Small language models (SLM)](README.md) · SLM archive · `slm-p02`

## Problem

You are tuning a roughly 400M-parameter decoder with a shared core that is called repeatedly. At each attention and feed-forward sublayer a learned router mixes two residual streams. One stream also receives the previous position's output from the first of two passes over the sequence. The starting implementation runs these operations eagerly with BF16 projections.

**Objective** · Increase the rate of input training tokens processed on one 80 GB H100.

### Constraints

- Keep both residual streams, the routing and feedback behavior, and the training loss. Changes to kernel execution and arithmetic precision are allowed.
- Use 4K-token sequences and two passes, each with eight core iterations and backpropagation through the final four core iterations. Do not shorten the unroll to improve the timing.
- Compare fitting configurations on the same GPU. This is training throughput, not time to a target loss.

## Measured results

On one H100, fusing two-stream operations, reusing projections and applying FP8 to selected backbone projections raised training throughput from 6,500 tokens per second with eager BF16 to 34,100.

- **Metric** · single-H100 training throughput (thousand input tokens/s)
- **Comparison** · Head-to-head comparison
- **Effect** · thousand additional input training tokens/s vs. native eager BF16

| ID | Intervention | Value | Effect |
|---|---|---:|---:|
| — | Native eager BF16, 400M two-stream looped transformer | 6.5 | — |
| A | Architecture-specific fused training path in BF16 | 31.5 | +25 |
| B | **Fused two-stream training with selective FP8 projections** · Winner | 34.1 | **+27.6** |

**Limits** · Direct comparison of three complete configurations against eager. B builds on A; it is not a measured FP8-only arm. The fused BF16 row cross-references a microbatch of four and no checkpointing; the exact native and FP8 microbatch settings are not stated in Table I.3, so this is not asserted to be a microbatch-matched kernel isolation. No 8-GPU data, calculated time-to-loss, inference latency or proven matched convergence are used.

## Interventions

### A. Architecture-specific fused training path in BF16

Fuse normalization and dynamic routing/mixing around the two-stream residual sublayers, retain only small routing statistics for backward, and reuse the shared core's BF16 weight casts over an optimizer step. Keep the optimized attention/MLP path in BF16.

*Source row* · Appendix Table I.3, 400M (4k) row, 1×H100 Fused BF16 → tok/s(k).

### B. Fused two-stream training with selective FP8 projections

Implement the fused two-stream routing and projection-reuse path, then use hybrid FP8 specifically on backbone linear projections; keep attention, the stream routers, embeddings and the vocabulary head at BF16/FP32.

*Source row* · Appendix Table I.3, 400M (4k) row, 1×H100 TE-FP8 → tok/s(k); Appendix I.2 for placement.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Do not merely compile the same eager graph, fuse only an attention kernel, or add FP8 backbone projections to this bundle (B).
- **B** · Do not just run the eager path at lower precision, quantize the entire model, cast only the token head, or leave the optimized projections in BF16 (A).

</details>

## Study details

- Appendix Table I.3 reports 6.5, 31.5 and 34.1 thousand training tokens/s for eager BF16, fused BF16 and selective FP8 on a single 80 GB H100. All three use the 400M two-stream model, 4K context, two passes, eight core iterations and four backpropagated core steps per pass.
- Appendix I.2 describes the fused router/stream-mixing kernels, reuse of weight casts, packed attention projection path and rematerialized squared-ReLU activations; the optional FP8 path targets backbone linear projections, not attention, routing or the token head.

## Sources

- [Recurloop Transformer: Superposition Across Depth and Tokens](https://arxiv.org/pdf/2612.03907) · 2026-12-02
  - Appendix I.3 table (printed visually as I.3), 400M (4k) row, only the first three single-H100 tok/s(k) subcolumns; Appendix I.1–I.2 and Table I.1 K=2 row for scope.
- [Publication record](https://arxiv.org/abs/2612.03907)
- [Case prompt](../../../archive/slm/data/cases.jsonl#L16) · [Answer key](../../../archive/slm/data/answers.jsonl#L16)

The [SLM IdeaBench README](../../../archive/slm/README.md) specifies Apache 2.0 for code only. Redistribution rights for the case data remain unconfirmed.

---

[← slm-p01](slm-p01.md) · [All cases](../../README.md) · [slm-p03 →](slm-p03.md)

# How can a ternary model process a 512-token prompt faster on an M1 Pro?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Small language models (SLM)](README.md) · SLM archive · `slm-p05`

## Problem

A roughly 1B-parameter ternary decoder runs locally on an M1 Pro laptop. Its batched linear kernels already use packed ternary indices and lookup tables of activation sums. The reference path divides output rows among six CPU workers and keeps each worker's preparation local, with no reuse across projections.

**Objective** · Increase measured whole-model prompt-processing throughput for a 512-token prefill.

### Constraints

- Use the same checkpoint, six CPU threads, and ternary lookup path. Keep the weights, activation rounding, and computed results unchanged relative to that path.
- Optimize the warm prefill itself; do not change the prompt length, count load-time work as prefill speed, or substitute single-token decoding.

## Measured results

On six M1 Pro CPU threads, sharing both activation quantization and lookup table construction raised median 512-token prefill throughput from 383.175 to 704.714 prompt tokens per second.

- **Metric** · measured whole-model prefill throughput (prompt tokens/s), median across repetitions then sessions
- **Comparison** · Head-to-head comparison
- **Effect** · prompt tokens/s gained versus neither sharing optimization

| ID | Intervention | Value | Effect |
|---|---|---:|---:|
| — | RegLUT within the same runtime, with both forms of sharing disabled (sh0) | 383.175 | — |
| A | Share the activation quantization only | 549.215 | +166.04 |
| B | **Share both activation quantization and activation lookup-table construction** · Winner | 704.714 | **+321.539** |
| C | Share lookup-table construction only | 502.608 | +119.433 |

**Limits** · This is a same-kernel two-factor ablation, not a comparison to stock ternary quantization, and reported effects are absolute differences from the neither-enabled median, not added marginal effects. Startup, weight repacking and batch-one generation are outside the timed metric. Shared lookup construction may duplicate boundary tiles when splitting work for balance; the ranking need not hold at other prompt lengths or thread counts.

## Interventions

### A. Share the activation quantization only

Quantize each shared input to INT8 once during the forward evaluation, reuse that buffer across workers and projections consuming it (e.g., Q/K/V or gate/up), and leave lookup-table construction replicated.

*Source row* · Pinned results/m1/share_summary.json, cells["t6|N512|sh1"].median; paper §4.5.

### B. Share both activation quantization and activation lookup-table construction

Quantize the shared activation once and reuse it across workers and linear projections that read it; also partition the lookup-table build so each activation/token tile's tables are built once across row blocks/workers apart from boundary duplication needed for balancing. Retain the same ternary kernels and integer math.

*Source row* · Pinned results/m1/share_summary.json, cells["t6|N512|rl"].median; paper §§4.5, 5.3 and Fig. 7.

### C. Share lookup-table construction only

Partition lookup-table construction across workers so output row blocks can consume one set of activation-dependent tables per token tile, except for split boundaries. Keep quantizing activations independently rather than reusing a graph-level quantized activation.

*Source row* · Pinned results/m1/share_summary.json, cells["t6|N512|sh2"].median; paper §4.5.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Cache weights or lookup tables only, use a different activation rounding rule, or also share the table build.
- **B** · Share just one of the two preparations, build a full copy of each table per worker, or try to reuse activation-dependent table entries across unrelated prompts.
- **C** · Only reuse a quantized activation buffer, add both forms of sharing, or share a cache of results across prompts.

</details>

## Study details

- The authors' M1 Pro Falcon3-1B TQ2_0 log for six CPU threads and 512 prompt tokens reports medians of 383.175 (neither feature), 549.215 (shared activation quantization), 502.608 (shared table build) and 704.714 prompt tokens/s (both). The recorded session values for both enabled are 702.01, 704.71 and 712.80 prompt tokens/s, above every logged session with either feature alone.
- Section 5.3 identifies this six-thread operating point as the 1.84× combined comparison. Sections 4.5–4.7 describe why both forms of sharing are exact relative to the same kernel path.

## Sources

- [RegLUT: Register-Blocked Lookup for Batched Ternary LLM Inference on Edge CPUs](https://arxiv.org/html/2612.08817v1) · 2026-12-05
  - ArXiv v1; §§4.5, 4.7 and 5.3, Fig. 7; authors' pinned results/m1/share_summary.json, cells t6|N512|sh0, sh1, sh2 and rl, median field.
- [Study data](https://github.com/oadtq/reglut/blob/5f2bc5351fb02aecdb2807e70358ff0adb47f38c/results/m1/share_summary.json)
- [Case prompt](../../../archive/slm/data/cases.jsonl#L19) · [Answer key](../../../archive/slm/data/answers.jsonl#L19)

The [SLM IdeaBench README](../../../archive/slm/README.md) specifies Apache 2.0 for code only. Redistribution rights for the case data remain unconfirmed.

---

[← slm-p04](slm-p04.md) · [All cases](../../README.md) · [slm-p06 →](slm-p06.md)

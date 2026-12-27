# How can a CPU score 64 queries against 341 document vectors faster?

[Research Proposals](../../README.md) › [Performance](../README.md) › [CPU kernels and inference](README.md) · OSS experiments · `oss-p001`

## Problem

A CPU search service receives 64 normalized queries at once and compares them with 341 resident 384-dimensional unit vectors. Python currently calls a dot product per pair.

**Objective** · Reduce mean process CPU time in microseconds per invocation on the stated input.

### Constraints

- Return the full 64 by 341 cosine matrix in float64. Both inputs are already normalized.
- Use one CPU thread. Preserve outputs to floating-point tolerance.

## Measured results

With **Batch GEMM**, mean CPU time per call fell from 26,622 µs to 471.91 µs. This intervention ranked first or tied for first in 9 of 9 paired observations.

**Metric** · CPU microseconds per call (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Pairwise Python dot products | 26,622.411 | — |
| A | One GEMV per query | 1,147.044 | +25,475.367 |
| B | **Batch GEMM** · Winner | 471.907 | **+26,150.504** |

**Limits** · The fixture uses cached ModelGrove MiniLM vectors. Search quality and encoder time are outside this kernel.

## Interventions

### A. One GEMV per query

Apply a matrix-vector product to the whole bank for each query separately.

### B. Batch GEMM

Multiply the query matrix by the transposed bank in one operation.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Batching all queries into one product.
- **B** · Running one dot call per query.

</details>

## Paired observations

Warm up and compare outputs first. Rotate order over 9 rounds and average within each timed batch. Calls per batch in baseline and label order [1, 3, 8]. Repeat identical prebuilt inputs after warm-up. Synthetic arrays use NumPy generator seed 942.

Times are in microseconds per call, rounded to three decimal places. Hardware and software details are in the [release record](../../../oss/data/release.json).

| Round | Baseline | A | B |
|---|---:|---:|---:|
| 1 | 26,321.038 | 1,207.97 | 478.124 |
| 2 | 26,559.494 | 1,096.758 | 463.155 |
| 3 | 26,807.514 | 1,172.705 | 468.799 |
| 4 | 26,411.072 | 1,185.587 | 477.718 |
| 5 | 26,494.958 | 1,082.937 | 462.711 |
| 6 | 26,855.825 | 1,148.104 | 480.404 |
| 7 | 26,490.021 | 1,184.185 | 476.749 |
| 8 | 26,958.699 | 1,118.497 | 469.213 |
| 9 | 26,703.077 | 1,126.656 | 470.291 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/runtime.py#L69-L93) · `runtime.py` · `cosine` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L88)
- [Case prompt](../../../oss/data/cases.jsonl#L88) · [Answer key](../../../oss/data/answers.jsonl#L88)

---

[← p17-compile-time](../recsys/p17-compile-time.md) · [All cases](../../README.md) · [oss-p002 →](oss-p002.md)

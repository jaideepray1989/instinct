# How can a fixed triangular transform whiten 96 observations faster?

[Research Proposals](../../README.md) › [Performance](../README.md) › [CPU kernels and inference](README.md) · OSS experiments · `oss-p008`

## Problem

A fixed well-conditioned lower triangular factor maps a batch of 96 observations to whitened vectors. The worker currently uses a general linear solver for each 64-vector separately.

**Objective** · Reduce mean process CPU time in microseconds per invocation on the stated input.

### Constraints

- The factor stays fixed between requests. Exclude one-time model initialization but include all work on each new input batch.
- Use one CPU thread. Preserve outputs to floating-point tolerance.

## Measured results

With **Precompute inverse**, mean CPU time per call fell from 3,580.2 µs to 24.92 µs. This intervention ranked first or tied for first in 9 of 9 paired observations.

**Metric** · CPU microseconds per call (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | One solve per column | 3,580.235 | — |
| A | Multiple right-hand sides | 103.334 | +3,476.901 |
| B | **Precompute inverse** · Winner | 24.92 | **+3,555.315** |

**Limits** · This synthetic factor is near identity. Explicit inversion may be unsuitable for poorly conditioned inputs.

## Interventions

### A. Multiple right-hand sides

Call one general solve on the joined right-hand sides.

### B. Precompute inverse

Cache the full inverse during initialization and multiply by incoming batches.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Computing and storing a separate inverse.
- **B** · Caching only the triangular factor.

</details>

## Paired observations

Warm up and compare outputs first. Rotate order over 9 rounds and average within each timed batch. Calls per batch in baseline and label order [1, 46, 139]. Repeat identical prebuilt inputs after warm-up. Synthetic arrays use NumPy generator seed 942.

Times are in microseconds per call, rounded to three decimal places. Hardware and software details are in the [release record](../../../oss/data/release.json).

| Round | Baseline | A | B |
|---|---:|---:|---:|
| 1 | 2,929.936 | 82.588 | 24.854 |
| 2 | 2,990.397 | 82.316 | 25.497 |
| 3 | 6,233.561 | 271.129 | 25.344 |
| 4 | 5,272.889 | 82.833 | 24.741 |
| 5 | 2,962.375 | 81.555 | 24.895 |
| 6 | 2,932.771 | 82.273 | 24.47 |
| 7 | 3,033.081 | 82.325 | 25.012 |
| 8 | 2,926.441 | 82.52 | 24.548 |
| 9 | 2,940.662 | 82.469 | 24.92 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/runtime.py#L305-L332) · `runtime.py` · `whiten` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L95)
- [Case prompt](../../../oss/data/cases.jsonl#L95) · [Answer key](../../../oss/data/answers.jsonl#L95)

---

[← oss-p007](oss-p007.md) · [All cases](../../README.md) · [oss-p009 →](oss-p009.md)

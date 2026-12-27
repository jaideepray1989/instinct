# How can a classifier speed up stable softmax across 1,024 rows?

[Research Proposals](../../README.md) › [Performance](../README.md) › [CPU kernels and inference](README.md) · OSS experiments · `oss-p012`

## Problem

A classifier loops over 1,024 rows of 128 logits. For each row it subtracts its maximum, exponentiates and divides by its sum. The worker needs all probabilities.

**Objective** · Reduce mean process CPU time in microseconds per invocation on the stated input.

### Constraints

- Preserve numerical stability and leave input values unchanged. Keep float64.
- Use one CPU thread. Preserve outputs to floating-point tolerance.

## Measured results

With **Full scratch buffer**, mean CPU time per call fell from 7,099.3 µs to 1,091.5 µs. This intervention ranked first or tied for first in 8 of 9 paired observations.

**Metric** · CPU microseconds per call (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Per-row normalization | 7,099.297 | — |
| A | Chunked normalization | 1,488.654 | +5,610.644 |
| B | **Full scratch buffer** · Winner | 1,091.532 | **+6,007.765** |

**Limits** · Logits are simulated. A small batch or larger output vocabulary may change buffer costs.

## Interventions

### A. Chunked normalization

Normalize independent blocks of 16 rows with vectorized row reductions.

### B. Full scratch buffer

Use one batch-wide shifted buffer, exponentiate into it and divide it in place by row sums.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · One full matrix or a single row per call.
- **B** · Allocating a separate full exponential array.

</details>

## Paired observations

Warm up and compare outputs first. Rotate order over 9 rounds and average within each timed batch. Calls per batch in baseline and label order [1, 2, 4]. Repeat identical prebuilt inputs after warm-up. Synthetic arrays use NumPy generator seed 942.

Times are in microseconds per call, rounded to three decimal places. Hardware and software details are in the [release record](../../../oss/data/release.json).

| Round | Baseline | A | B |
|---|---:|---:|---:|
| 1 | 7,017.609 | 1,463.982 | 2,088.868 |
| 2 | 7,098.359 | 1,754.705 | 970.358 |
| 3 | 6,940.794 | 1,459.425 | 966.688 |
| 4 | 7,417.055 | 1,446.791 | 971.155 |
| 5 | 6,968.616 | 1,453.512 | 964.197 |
| 6 | 6,959.052 | 1,444.804 | 964.202 |
| 7 | 7,635.911 | 1,471.518 | 964.713 |
| 8 | 6,933.113 | 1,441.909 | 963.381 |
| 9 | 6,923.168 | 1,461.238 | 970.228 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/runtime.py#L462-L486) · `runtime.py` · `softmax` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L99)
- [Case prompt](../../../oss/data/cases.jsonl#L99) · [Answer key](../../../oss/data/answers.jsonl#L99)

---

[← oss-p011](oss-p011.md) · [All cases](../../README.md) · [oss-p013 →](../storage/oss-p013.md)

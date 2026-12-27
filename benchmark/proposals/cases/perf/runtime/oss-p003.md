# How can a CPU sum 80,000 gradient updates with repeated row IDs faster?

[Research Proposals](../../README.md) › [Performance](../README.md) › [CPU kernels and inference](README.md) · OSS experiments · `oss-p003`

## Problem

A CPU optimizer accumulates 80,000 scalar updates into 4,096 possible rows in a Python loop. Updates arrive in arbitrary order with repeated IDs.

**Objective** · Reduce mean process CPU time in microseconds per invocation on the stated input.

### Constraints

- Allocate a new dense result and sum all repeated IDs on each invocation.
- Use one CPU thread. Preserve outputs to floating-point tolerance.

## Measured results

With **Weighted histogram**, mean CPU time per call fell from 21,143 µs to 120.34 µs. This intervention ranked first or tied for first in 9 of 9 paired observations.

**Metric** · CPU microseconds per call (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Sequential Python updates | 21,143.313 | — |
| A | **Weighted histogram** · Winner | 120.342 | **+21,022.971** |
| B | Sorted reductions | 2,927.731 | +18,215.582 |

**Limits** · Row IDs are uniform and simulated. Each update contains one scalar.

## Interventions

### A. Weighted histogram

Compute one weighted bincount over row IDs with the full minimum length.

### B. Sorted reductions

Sort by ID each call and sum contiguous runs with reduceat.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Counting occurrences without weights.
- **B** · Presorting outside the timed kernel.

</details>

## Paired observations

Warm up and compare outputs first. Rotate order over 9 rounds and average within each timed batch. Calls per batch in baseline and label order [1, 32, 1]. Repeat identical prebuilt inputs after warm-up. Synthetic arrays use NumPy generator seed 942.

Times are in microseconds per call, rounded to three decimal places. Hardware and software details are in the [release record](../../../oss/data/release.json).

| Round | Baseline | A | B |
|---|---:|---:|---:|
| 1 | 21,232.825 | 119.178 | 2,954.484 |
| 2 | 20,645.23 | 124.154 | 2,870.088 |
| 3 | 20,877.095 | 118.583 | 2,991.238 |
| 4 | 20,898.597 | 118.834 | 2,893.703 |
| 5 | 22,688.354 | 126.034 | 2,775.647 |
| 6 | 21,456.238 | 119.501 | 3,091.017 |
| 7 | 21,198.444 | 117.852 | 2,934.183 |
| 8 | 20,645.65 | 118.784 | 2,890.648 |
| 9 | 20,647.383 | 120.157 | 2,948.574 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/runtime.py#L143-L167) · `runtime.py` · `scatter` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L90)
- [Case prompt](../../../oss/data/cases.jsonl#L90) · [Answer key](../../../oss/data/answers.jsonl#L90)

---

[← oss-p002](oss-p002.md) · [All cases](../../README.md) · [oss-p004 →](oss-p004.md)

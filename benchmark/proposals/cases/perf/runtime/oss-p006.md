# How can a CPU compute all pairwise squared embedding distances faster?

[Research Proposals](../../README.md) › [Performance](../README.md) › [CPU kernels and inference](README.md) · OSS experiments · `oss-p006`

## Problem

A clustering step materializes an 80 by 160 by 384 tensor of pairwise differences before squaring and summing the feature axis. The input batches change on every call.

**Objective** · Reduce mean process CPU time in microseconds per invocation on the stated input.

### Constraints

- Return all squared Euclidean distances in float64. Include any norm calculations in the timed call.
- Use one CPU thread. Preserve outputs to floating-point tolerance.

## Measured results

With **Gram expansion**, mean CPU time per call fell from 8,340.2 µs to 377.51 µs. This intervention ranked first or tied for first in 9 of 9 paired observations.

**Metric** · CPU microseconds per call (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Broadcast differences | 8,340.153 | — |
| A | Compiled pair loop | 1,679.407 | +6,660.747 |
| B | **Gram expansion** · Winner | 377.506 | **+7,962.647** |

**Limits** · This uses disjoint slices of normalized MiniLM embeddings. Near-identical vectors can magnify rounding error in the expansion.

## Interventions

### A. Compiled pair loop

Use SciPy cdist with sqeuclidean.

### B. Gram expansion

Combine squared row norms with negative twice the matrix of pairwise dots.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · A dot-product expansion.
- **B** · Using only cosine scores.

</details>

## Paired observations

Warm up and compare outputs first. Rotate order over 9 rounds and average within each timed batch. Calls per batch in baseline and label order [1, 2, 9]. Repeat identical prebuilt inputs after warm-up. Synthetic arrays use NumPy generator seed 942.

Times are in microseconds per call, rounded to three decimal places. Hardware and software details are in the [release record](../../../oss/data/release.json).

| Round | Baseline | A | B |
|---|---:|---:|---:|
| 1 | 8,191.539 | 1,665.042 | 382.556 |
| 2 | 8,267.091 | 1,672.723 | 367.323 |
| 3 | 8,461.391 | 1,718.306 | 389.994 |
| 4 | 8,333.74 | 1,657.014 | 375.119 |
| 5 | 8,463.414 | 1,625.067 | 371.967 |
| 6 | 8,563.803 | 1,768.045 | 387.87 |
| 7 | 8,281.543 | 1,675.668 | 375.267 |
| 8 | 8,383.735 | 1,648.021 | 354.793 |
| 9 | 8,115.125 | 1,684.776 | 392.669 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/runtime.py#L245-L269) · `runtime.py` · `distance` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L93)
- [Case prompt](../../../oss/data/cases.jsonl#L93) · [Answer key](../../../oss/data/answers.jsonl#L93)

---

[← oss-p005](oss-p005.md) · [All cases](../../README.md) · [oss-p007 →](oss-p007.md)

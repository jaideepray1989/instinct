# How can a feature tower project 1,024 category IDs faster?

[Research Proposals](../../README.md) › [Performance](../README.md) › [CPU kernels and inference](README.md) · OSS experiments · `oss-p009`

## Problem

A feature tower builds a 1,024 by 512 dense one-hot matrix from integer category IDs and multiplies it by a 512 by 96 learned weight matrix.

**Objective** · Reduce mean process CPU time in microseconds per invocation on the stated input.

### Constraints

- Keep exactly one active category per example, repeated categories and the original row order. Start with integer IDs.
- Use one CPU thread. Preserve outputs to floating-point tolerance.

## Measured results

With **Indexed read**, mean CPU time per call fell from 2,795.1 µs to 30.803 µs. This intervention ranked first or tied for first in 9 of 9 paired observations.

**Metric** · CPU microseconds per call (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Dense one-hot projection | 2,795.087 | — |
| A | CSR projection | 83.557 | +2,711.53 |
| B | **Indexed read** · Winner | 30.803 | **+2,764.284** |

**Limits** · The synthetic projection has no bias. Optimizer costs and gradients are outside the measurement.

## Interventions

### A. CSR projection

Construct a sparse CSR one-hot matrix then multiply by the dense weights.

### B. Indexed read

Directly gather weight rows by category ID.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Storing the weight matrix sparsely.
- **B** · Changing the input to multi-hot.

</details>

## Paired observations

Warm up and compare outputs first. Rotate order over 9 rounds and average within each timed batch. Calls per batch in baseline and label order [1, 30, 119]. Repeat identical prebuilt inputs after warm-up. Synthetic arrays use NumPy generator seed 942.

Times are in microseconds per call, rounded to three decimal places. Hardware and software details are in the [release record](../../../oss/data/release.json).

| Round | Baseline | A | B |
|---|---:|---:|---:|
| 1 | 2,760.915 | 83.176 | 30.577 |
| 2 | 2,777.59 | 83.337 | 30.682 |
| 3 | 2,768.537 | 85.561 | 30.538 |
| 4 | 2,736.258 | 82.072 | 30.824 |
| 5 | 2,866.963 | 81.734 | 30.767 |
| 6 | 2,815.246 | 84.863 | 30.767 |
| 7 | 2,787.083 | 83.075 | 30.962 |
| 8 | 2,844.78 | 80.909 | 31.09 |
| 9 | 2,798.411 | 87.289 | 31.024 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/runtime.py#L348-L372) · `runtime.py` · `lookup` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L96)
- [Case prompt](../../../oss/data/cases.jsonl#L96) · [Answer key](../../../oss/data/answers.jsonl#L96)

---

[← oss-p008](oss-p008.md) · [All cases](../../README.md) · [oss-p010 →](oss-p010.md)

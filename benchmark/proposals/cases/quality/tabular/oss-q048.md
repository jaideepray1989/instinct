# How can 80 sensor channels predict five related quality scores with few samples?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Tabular models and forecasting](README.md) · OSS experiments · `oss-q048`

## Problem

Eighty sensor channels are available for fewer than eighty labeled samples. Engineers need five continuous quality scores for each sample. They believe the same small set of sensors drives all five outputs, with different coefficients. The current estimator is ridge regression for each score.

**Objective** · Minimize the unweighted mean of held-out RMSEs across the five scores.

### Constraints

- Keep an affine predictor for every output.
- Train on the same matrix of complete labels and sensor readings.

## Measured results

With **Joint sparsity**, mean per-output RMSE fell from 2.5481 to 1.3256. This intervention ranked first or tied for first in 4 of 5 paired observations.

**Metric** · mean per-output RMSE (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Independent ridge objectives | 2.548083339 | — |
| A | Independent sparsity | 1.379708191 | +1.168375148 |
| B | **Joint sparsity** · Winner | 1.325646709 | **+1.22243663** |

**Limits** · The common support is built into this simulation. Penalty strengths are fixed, so differences include regularization choices.

## Interventions

### A. Independent sparsity

Apply elementwise L1 penalties with alpha 0.2 independently per output.

### B. Joint sparsity

Apply a sum of row L2 norms across the coefficient matrix with alpha 0.4.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Group penalties tying sensors across outputs.
- **B** · An elementwise L1 penalty.

</details>

## Paired observations

Simulate 105 standard normal vectors of dimension 80. The first six rows of an 80 by 5 coefficient matrix have independent standard normal entries, the rest are zero. Add normal noise of SD 1.2 per score. Random 70/30 split. Paired split seeds 17, 41, 73, 101, 137.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 2.83296354 | 1.31496751 | 1.231335214 |
| 41 | 2.750097189 | 1.397560989 | 1.418323743 |
| 73 | 2.333153579 | 1.492751123 | 1.444679602 |
| 101 | 2.378660452 | 1.302383458 | 1.205281524 |
| 137 | 2.445541938 | 1.390877874 | 1.328613465 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/tabular.py#L1356-L1392) · `tabular.py` · `shared-support` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L48)
- [Case prompt](../../../oss/data/cases.jsonl#L48) · [Answer key](../../../oss/data/answers.jsonl#L48)

---

[← oss-q047](oss-q047.md) · [All cases](../../README.md) · [oss-q049 →](oss-q049.md)

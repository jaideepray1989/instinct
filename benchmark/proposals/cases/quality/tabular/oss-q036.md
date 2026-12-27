# How can a regression model withstand inflated disease progression scores?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Tabular models and forecasting](README.md) · OSS experiments · `oss-q036`

## Problem

A registry contains ten baseline measurements and an annual progression score. An import error inflated roughly a tenth of training scores by a large amount. Affected row identifiers were lost. The current linear least squares model is evaluated on clean records.

**Objective** · Minimize RMSE on held-out uncorrupted outcomes.

### Constraints

- Retain a single affine model on standardized inputs.
- Do not use clean outcomes to identify corrupted training records.

## Measured results

With **Huber loss**, mean RMSE fell from 85.717 to 59.263. This intervention ranked first or tied for first in 5 of 5 paired observations.

**Metric** · RMSE (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Least squares on imported targets | 85.716996748 | — |
| A | **Huber loss** · Winner | 59.262838334 | **+26.454158414** |
| B | Consensus fit | 84.64294752 | +1.074049228 |
| C | Median fit | 60.31206439 | +25.404932358 |

**Limits** · The corruption mechanism is synthetic, additive and one-sided. Ordinary heavy-tailed noise can behave differently.

## Interventions

### A. Huber loss

Use Huber regression with a fitted scale and linear penalty on large residuals.

### B. Consensus fit

Use RANSAC to identify inliers and fit least squares on them.

### C. Median fit

Fit an unpenalized conditional median by absolute error minimization.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Discarding all large residuals.
- **B** · Filtering solely by the empirical target quantiles.
- **C** · Replacing each training label with a neighborhood median.

</details>

## Paired observations

scikit-learn Diabetes, raw features, random 70/30 split. Add 500 units to 31 randomly chosen training outcomes only. Paired split seeds 17, 41, 73, 101, 137.

| Seed | Baseline | A | B | C |
|---|---:|---:|---:|---:|
| 17 | 96.765160331 | 61.059414643 | 119.64913148 | 61.129278505 |
| 41 | 85.746031579 | 60.532500531 | 70.589299364 | 63.007399816 |
| 73 | 82.861524891 | 59.066632833 | 71.355981612 | 61.182163644 |
| 101 | 83.656558123 | 60.92962151 | 79.123865637 | 61.061197198 |
| 137 | 79.555708813 | 54.726022151 | 82.496459504 | 55.180282786 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/tabular.py#L757-L797) · `tabular.py` · `registry-errors` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L36)
- [Case prompt](../../../oss/data/cases.jsonl#L36) · [Answer key](../../../oss/data/answers.jsonl#L36)

---

[← oss-q035](oss-q035.md) · [All cases](../../README.md) · [oss-q037 →](oss-q037.md)

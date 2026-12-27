# How can a diagnostic classifier screen 330 measurements with about 400 samples?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Tabular models and forecasting](README.md) · OSS experiments · `oss-q031`

## Problem

A ridge-penalized logistic model ranks cell specimens from standardized morphology measurements. A research panel expanded the input from thirty columns to 330, many likely irrelevant. There are only about four hundred training rows.

**Objective** · Maximize ROC AUC on held-out diagnoses.

### Constraints

- Retain logistic regression as the final estimator.
- Any feature reduction must use only training data and emit at most thirty columns.

## Measured results

With **ANOVA screen**, mean ROC AUC rose from 0.98242 to 0.99506. This intervention ranked first or tied for first in 4 of 5 paired observations.

**Metric** · ROC AUC (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | All 330 standardized columns | 0.982418224 | — |
| A | **ANOVA screen** · Winner | 0.995064252 | **+0.012646028** |
| B | Sparse screen | 0.993545561 | +0.011127337 |
| C | Principal subspace | 0.985309579 | +0.002891355 |

**Limits** · The nuisance measurements are simulated independent noise, unlike potentially correlated real assays.

## Interventions

### A. ANOVA screen

Keep the thirty features with largest one-way F statistics.

### B. Sparse screen

Keep up to thirty nonzero coefficients of an L1 logistic selector.

### C. Principal subspace

Use thirty leading principal components of standardized training rows.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Testing joint predictive importance.
- **B** · Using the selector as the final model.
- **C** · Using supervised projection.

</details>

## Paired observations

scikit-learn Wisconsin diagnostic breast cancer, stratified 70/30 split. Append 300 independent standard Gaussian noise columns. Benign is the positive class. Paired split seeds 17, 41, 73, 101, 137.

| Seed | Baseline | A | B | C |
|---|---:|---:|---:|---:|
| 17 | 0.987879673 | 0.994742991 | 0.99255257 | 0.984375 |
| 41 | 0.980286215 | 0.99401285 | 0.990654206 | 0.978971963 |
| 73 | 0.979556075 | 0.997809579 | 0.996787383 | 0.989778037 |
| 101 | 0.977073598 | 0.993428738 | 0.995911215 | 0.982330607 |
| 137 | 0.987295561 | 0.995327103 | 0.99182243 | 0.99109229 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/tabular.py#L430-L475) · `tabular.py` · `noisy-panel` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L31)
- [Case prompt](../../../oss/data/cases.jsonl#L31) · [Answer key](../../../oss/data/answers.jsonl#L31)

---

[← oss-q030](oss-q030.md) · [All cases](../../README.md) · [oss-q032 →](oss-q032.md)

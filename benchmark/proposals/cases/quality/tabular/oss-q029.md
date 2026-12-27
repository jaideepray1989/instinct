# How should a flower classifier model correlations among petal and sepal sizes?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Tabular models and forecasting](README.md) · OSS experiments · `oss-q029`

## Problem

A specimen identification tool fits one Gaussian per species, assuming that sepal length, sepal width, petal length and petal width vary independently within each species. It needs trustworthy three-way probabilities on a small dataset.

**Objective** · Minimize held-out multiclass log loss.

### Constraints

- Retain a Gaussian likelihood for each species and empirical priors.
- Use all four measurements without adding interaction features.

## Measured results

With **Class-specific covariance**, mean log loss fell from 0.24198 to 0.068865. This intervention ranked first or tied for first in 4 of 5 paired observations.

**Metric** · log loss (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Independent Gaussian features | 0.241980559 | — |
| A | Pooled covariance | 0.076505414 | +0.165475145 |
| B | **Class-specific covariance** · Winner | 0.068864894 | **+0.173115665** |

**Limits** · A handful of confidently wrong predictions can dominate this loss on Iris.

## Interventions

### A. Pooled covariance

Estimate a single full within-class covariance shared by all species.

### B. Class-specific covariance

Fit a separate unregularized full covariance to each species.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · A different matrix for each species.
- **B** · Shared or diagonal matrices.

</details>

## Paired observations

scikit-learn Iris, stratified 70/30 split. Paired split seeds 17, 41, 73, 101, 137.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 0.335869766 | 0.052473331 | 0.042035024 |
| 41 | 0.213451018 | 0.107270695 | 0.065080816 |
| 73 | 0.157880321 | 0.052845584 | 0.047535282 |
| 101 | 0.201529575 | 0.091713771 | 0.125342764 |
| 137 | 0.301172114 | 0.078223687 | 0.064330585 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/tabular.py#L321-L354) · `tabular.py` · `species-density` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L29)
- [Case prompt](../../../oss/data/cases.jsonl#L29) · [Answer key](../../../oss/data/answers.jsonl#L29)

---

[← oss-q028](oss-q028.md) · [All cases](../../README.md) · [oss-q030 →](oss-q030.md)

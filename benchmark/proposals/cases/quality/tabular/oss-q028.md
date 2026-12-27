# Which two numbers should a wine analyzer send to a cultivar classifier?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Tabular models and forecasting](README.md) · OSS experiments · `oss-q028`

## Problem

An instrument can calculate all thirteen wine assays, but its interface can send only two real numbers per sample to a downstream cultivar classifier. Currently it sends the top two principal component scores from standardized measurements.

**Objective** · Minimize held-out multiclass log loss.

### Constraints

- Transmit only two linear combinations or two selected measurements.
- Keep the downstream multinomial logistic regression and standardize the original columns.

## Measured results

With **Discriminant axes**, mean log loss fell from 0.142 to 0.034974. This intervention ranked first or tied for first in 5 of 5 paired observations.

**Metric** · log loss (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | First two principal components | 0.142003585 | — |
| A | **Discriminant axes** · Winner | 0.034973591 | **+0.107029994** |
| B | Marginal tests | 0.286503536 | -0.144499951 |

**Limits** · The transmitted feature scales also affect the effective penalty in the logistic classifier.

## Interventions

### A. Discriminant axes

Project onto the two linear discriminant coordinates using training labels.

### B. Marginal tests

Select the two columns with the highest univariate ANOVA F scores.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Selecting two individual features.
- **B** · Selecting coefficients from a fitted classifier.

</details>

## Paired observations

scikit-learn Wine, stratified 70/30 split. Paired split seeds 17, 41, 73, 101, 137.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 0.099113459 | 0.021007685 | 0.225182095 |
| 41 | 0.165807825 | 0.037201413 | 0.285591073 |
| 73 | 0.092985801 | 0.026458456 | 0.263980208 |
| 101 | 0.198173965 | 0.051886748 | 0.286090168 |
| 137 | 0.153936874 | 0.038313651 | 0.371674135 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/tabular.py#L282-L315) · `tabular.py` · `two-sensors` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L28)
- [Case prompt](../../../oss/data/cases.jsonl#L28) · [Answer key](../../../oss/data/answers.jsonl#L28)

---

[← oss-q027](oss-q027.md) · [All cases](../../README.md) · [oss-q029 →](oss-q029.md)

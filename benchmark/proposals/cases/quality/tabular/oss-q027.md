# Which tree ensemble gives better probability estimates for wine cultivars?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Tabular models and forecasting](README.md) · OSS experiments · `oss-q027`

## Problem

A single unpruned CART tree on thirteen chemical measurements gives different cultivar boundaries after small changes to the training sample. We can now afford multiple trees but want to preserve axis-aligned splits.

**Objective** · Minimize the multiclass Brier score on held-out wine samples.

### Constraints

- Use no more than 64 trees with no depth cap.
- Do not add features or change the Gini criterion.

## Measured results

With **Random forest**, mean Brier score fell from 0.2 to 0.050635. This intervention ranked first or tied for first in 3 of 5 paired observations.

**Metric** · Brier score (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | One CART tree | 0.2 | — |
| A | Bagging | 0.057647931 | +0.142352069 |
| B | **Random forest** · Winner | 0.050634766 | **+0.149365234** |
| C | Extra trees | 0.055978733 | +0.144021267 |

**Limits** · The ensembles differ in both sampling and split search. This compares complete recipes.

## Interventions

### A. Bagging

Bootstrap 64 CART trees, considering all features at each node.

### B. Random forest

Bootstrap trees and subsample about the square root of the features per split.

### C. Extra trees

Use full rows and random thresholds on random feature subsets.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Random subsets of columns per split.
- **B** · Choosing random thresholds.
- **C** · Optimizing every possible threshold.

</details>

## Paired observations

scikit-learn Wine, stratified 70/30 split. Paired split seeds 17, 41, 73, 101, 137.

| Seed | Baseline | A | B | C |
|---|---:|---:|---:|---:|
| 17 | 0.074074074 | 0.040934245 | 0.044813368 | 0.055121528 |
| 41 | 0.333333333 | 0.063322844 | 0.048448351 | 0.054334852 |
| 73 | 0.111111111 | 0.046875 | 0.037615741 | 0.048095703 |
| 101 | 0.222222222 | 0.04554579 | 0.041829427 | 0.049931279 |
| 137 | 0.259259259 | 0.091561777 | 0.080466942 | 0.072410301 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/tabular.py#L173-L213) · `tabular.py` · `assay-ensemble` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L27)
- [Case prompt](../../../oss/data/cases.jsonl#L27) · [Answer key](../../../oss/data/answers.jsonl#L27)

---

[← q54-tabular-models-latency](q54-tabular-models-latency.md) · [All cases](../../README.md) · [oss-q028 →](oss-q028.md)

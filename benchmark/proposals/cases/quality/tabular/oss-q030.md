# Can unlabeled flowers improve species identification with only nine labels?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Tabular models and forecasting](README.md) · OSS experiments · `oss-q030`

## Problem

A collection holds four measurements per flower and only three expert-labeled examples for each of three species. The system standardizes measurements across the development collection and fits logistic regression on the nine labeled rows.

**Objective** · Maximize species accuracy on newly arriving flowers.

### Constraints

- No more labels can be purchased.
- Only development rows may participate in semi-supervised fitting.

## Measured results

With **Graph label spreading**, mean accuracy rose from 0.8 to 0.81778. This intervention ranked first or tied for first in 3 of 5 paired observations.

**Metric** · accuracy (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Labeled-only logistic regression | 0.8 | — |
| A | **Graph label spreading** · Winner | 0.817777778 | **+0.017777778** |
| B | Confidence self-training | 0.702222222 | -0.097777778 |

**Limits** · The labeled set is balanced by construction. Unlabeled flowers come from the same source as the evaluation set.

## Interventions

### A. Graph label spreading

Diffuse labels over an RBF similarity graph (gamma one) of development rows.

### B. Confidence self-training

Refit logistic regression with five more high-confidence pseudo-labels per step for ten steps.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Training a nearest-neighbor classifier on the nine labels alone.
- **B** · Selecting all examples above a fixed confidence threshold.

</details>

## Paired observations

scikit-learn Iris, stratified 70/30 split. Hide all but three training labels per class. Paired split seeds 17, 41, 73, 101, 137.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 0.755555556 | 0.8 | 0.733333333 |
| 41 | 0.866666667 | 0.8 | 0.777777778 |
| 73 | 0.911111111 | 0.866666667 | 0.755555556 |
| 101 | 0.822222222 | 0.866666667 | 0.755555556 |
| 137 | 0.644444444 | 0.755555556 | 0.488888889 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/tabular.py#L376-L409) · `tabular.py` · `species-labels` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L30)
- [Case prompt](../../../oss/data/cases.jsonl#L30) · [Answer key](../../../oss/data/answers.jsonl#L30)

---

[← oss-q029](oss-q029.md) · [All cases](../../README.md) · [oss-q031 →](oss-q031.md)

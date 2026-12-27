# How should a model handle lab values that go missing more often when high?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Tabular models and forecasting](README.md) · OSS experiments · `oss-q035`

## Problem

A data export omits some body mass, blood pressure and serum readings. Omission rates rise for high values. A ridge model on standardized features currently substitutes the observed training median for each missing measurement.

**Objective** · Minimize progression RMSE with the same export behavior at inference.

### Constraints

- Keep the ridge penalty at two and the exporter's existing scaling.
- Do not recover omitted values from another source or discard incomplete records.

## Measured results

With **Median plus flags**, mean RMSE fell from 63.815 to 59.522. This intervention ranked first or tied for first in 5 of 5 paired observations.

**Metric** · RMSE (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Median fill | 63.814650628 | — |
| A | **Median plus flags** · Winner | 59.522091334 | **+4.292559294** |
| B | Neighbor fill | 62.726154707 | +1.088495921 |

**Limits** · Missingness is simulated after scaling. In a deployment without pre-export scaling the information available would differ.

## Interventions

### A. Median plus flags

Append a missingness indicator per affected field alongside median filling.

### B. Neighbor fill

Replace each missing value by the uniform average of five observed neighbors with nan-aware Euclidean distance.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · A single count of missing fields.
- **B** · Appending missingness indicators.

</details>

## Paired observations

scikit-learn Diabetes, raw features, random 70/30 split. Standardize from training data before simulated export. Mask BMI, BP and s5 independently with probability sigmoid(2z − 1). Paired split seeds 17, 41, 73, 101, 137.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 65.291563238 | 59.789780374 | 63.723691945 |
| 41 | 66.026574773 | 60.972322614 | 65.049555116 |
| 73 | 61.073511169 | 59.954167947 | 61.219094512 |
| 101 | 63.760231616 | 59.925838852 | 63.169681528 |
| 137 | 62.921372343 | 56.968346885 | 60.468750432 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/tabular.py#L715-L749) · `tabular.py` · `missing-labs` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L35)
- [Case prompt](../../../oss/data/cases.jsonl#L35) · [Answer key](../../../oss/data/answers.jsonl#L35)

---

[← oss-q034](oss-q034.md) · [All cases](../../README.md) · [oss-q036 →](oss-q036.md)

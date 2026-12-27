# How should a conversion model encode merchant IDs with few observations?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Tabular models and forecasting](README.md) · OSS experiments · `oss-q038`

## Problem

A conversion model receives only a merchant's arbitrary integer ID. It fits a logistic regression treating this number as continuous. There are about two hundred merchants, several with only a few observed outcomes.

**Objective** · Maximize ROC AUC for held-out binary conversions.

### Constraints

- Retain logistic regression on the encoded input.
- Use only training outcomes and no external merchant metadata.

## Measured results

With **One-hot effects**, mean ROC AUC rose from 0.52256 to 0.74229. This intervention ranked first or tied for first in 4 of 5 paired observations.

**Metric** · ROC AUC (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Ordinal merchant ID | 0.522560566 | — |
| A | **One-hot effects** · Winner | 0.742288254 | **+0.219727688** |
| B | Cross-fitted target encoding | 0.738121593 | +0.215561027 |

**Limits** · The split estimates performance on new visits to mostly familiar merchants, not cold-start merchant transfer.

## Interventions

### A. One-hot effects

Assign a binary indicator to each merchant, ignoring unseen categories.

### B. Cross-fitted target encoding

Use a smoothed out-of-fold conversion mean for each training ID and a training-only map for inference.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Grouping adjacent numeric codes into bins.
- **B** · Using each visit's own label in its input.

</details>

## Paired observations

Simulate 1,800 visits to 200 equally likely merchants with independent normal log odds (SD 1.4) and Bernoulli outcomes. Random 70/30 split by visit. Paired split seeds 17, 41, 73, 101, 137.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 0.513808209 | 0.735817575 | 0.733792005 |
| 41 | 0.541454266 | 0.704069855 | 0.700882123 |
| 73 | 0.473340192 | 0.737722908 | 0.72766118 |
| 101 | 0.564281374 | 0.751332578 | 0.742632844 |
| 137 | 0.519918788 | 0.782498354 | 0.785639816 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/tabular.py#L854-L888) · `tabular.py` · `merchant-encoding` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L38)
- [Case prompt](../../../oss/data/cases.jsonl#L38) · [Answer key](../../../oss/data/answers.jsonl#L38)

---

[← oss-q037](oss-q037.md) · [All cases](../../README.md) · [oss-q039 →](oss-q039.md)

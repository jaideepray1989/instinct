# How can a repair shop reduce absolute errors on widely varying bills?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Tabular models and forecasting](README.md) · OSS experiments · `oss-q044`

## Problem

A shop estimates positive repair costs by least squares on three measurements. Costs span orders of magnitude, and errors appear proportional to the bill. Payments will be evaluated by absolute error in currency units.

**Objective** · Minimize held-out mean absolute error.

### Constraints

- Retain a linear predictor or a log-linear predictor.
- Use the same inputs and all available costs.

## Measured results

With **Geometric prediction**, mean absolute error fell from 15.731 to 8.6651. This intervention ranked first or tied for first in 5 of 5 paired observations.

**Metric** · mean absolute error (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Least squares on raw cost | 15.73118215 | — |
| A | **Geometric prediction** · Winner | 8.665068199 | **+7.066113951** |
| B | Gamma prediction | 9.524133116 | +6.207049034 |

**Limits** · Symmetric log noise makes the conditional median and mean diverge. A squared error objective would favor a different estimand.

## Interventions

### A. Geometric prediction

Fit least squares on log costs and exponentiate without mean adjustment.

### B. Gamma prediction

Fit a gamma generalized linear model with log link on original costs.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Multiplying by a residual-based retransformation factor.
- **B** · Squared errors on transformed costs.

</details>

## Paired observations

Simulate 900 standard normal feature rows. Log cost equals 2 + x1 − 0.6 x2 plus independent Gaussian noise of SD 0.7. Random 70/30 split. Paired split seeds 17, 41, 73, 101, 137.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 15.633037094 | 7.735728478 | 8.999814453 |
| 41 | 15.4026676 | 8.138184417 | 9.190559865 |
| 73 | 16.829862999 | 10.400148242 | 10.996406424 |
| 101 | 16.012742133 | 9.232057557 | 9.653863066 |
| 137 | 14.777600924 | 7.819222304 | 8.780021773 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/tabular.py#L1152-L1190) · `tabular.py` · `positive-costs` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L44)
- [Case prompt](../../../oss/data/cases.jsonl#L44) · [Answer key](../../../oss/data/answers.jsonl#L44)

---

[← oss-q043](oss-q043.md) · [All cases](../../README.md) · [oss-q045 →](oss-q045.md)

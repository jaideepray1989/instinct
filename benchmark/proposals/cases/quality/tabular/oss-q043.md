# How can a model predict spending per visit when most shoppers buy nothing?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Tabular models and forecasting](README.md) · OSS experiments · `oss-q043`

## Problem

A linear least squares model forecasts spend from four attributes. Most visits end without a purchase. The drivers of a purchase may differ from those controlling how much buyers spend. Positive payments are right-skewed.

**Objective** · Minimize per-visit spend RMSE including nonbuyers.

### Constraints

- Use only the four visit attributes.
- Predict a single unconditional expected spend per visit.

## Measured results

With **Two-part model**, mean RMSE fell from 4.4808 to 3.9944. This intervention ranked first or tied for first in 5 of 5 paired observations.

**Metric** · RMSE (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Ordinary least squares | 4.480780231 | — |
| A | **Two-part model** · Winner | 3.994393197 | **+0.486387034** |
| B | Compound score | 5.240191409 | -0.759411178 |

**Limits** · The simulated purchase and amount components are conditionally independent. Real selection effects may violate this.

## Interventions

### A. Two-part model

Multiply logistic purchase probability by log-link gamma regression fitted on positive payments.

### B. Compound score

Fit one log-link Tweedie regressor with power 1.5 on all rows.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Using a hard purchase threshold or fitting spend on all visits.
- **B** · Separately fitting incidence and amount.

</details>

## Paired observations

Simulate 2,000 visits with standard normal attributes. Purchase log odds are 2.5 x1 − 1. Positive spend follows a gamma law with shape 5 and log scale 0.65 x2 + 0.3 x3. Random 70/30 split. Paired split seeds 17, 41, 73, 101, 137.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 5.184074118 | 4.450011677 | 4.986727186 |
| 41 | 4.080290416 | 3.749560479 | 3.929339043 |
| 73 | 4.266768126 | 3.582406281 | 7.135593141 |
| 101 | 4.163773661 | 3.939540183 | 5.035595187 |
| 137 | 4.708994835 | 4.250447365 | 5.113702486 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/tabular.py#L1112-L1146) · `tabular.py` · `zero-spend` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L43)
- [Case prompt](../../../oss/data/cases.jsonl#L43) · [Answer key](../../../oss/data/answers.jsonl#L43)

---

[← oss-q042](oss-q042.md) · [All cases](../../README.md) · [oss-q044 →](oss-q044.md)

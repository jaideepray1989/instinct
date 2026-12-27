# How can a model predict power draw beyond the highest tested load?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Tabular models and forecasting](README.md) · OSS experiments · `oss-q049`

## Problem

A forest regressor predicts power draw from load. Lab measurements cover loads from zero to one, with a smooth upward trend that steepens at high loads. An upcoming experiment requires estimates between one and 1.3.

**Objective** · Minimize power RMSE over the higher-load test range.

### Constraints

- No labels above one are available during fitting.
- Retain load as the only input and avoid external physical constants.

## Measured results

With **Global curvature**, mean RMSE fell from 1.3307 to 0.15671. This intervention ranked first or tied for first in 5 of 5 paired observations.

**Metric** · RMSE (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Random forest with 50 trees | 1.330712976 | — |
| A | **Global curvature** · Winner | 0.156710168 | **+1.174002808** |
| B | Linear spline continuation | 0.276665358 | +1.054047618 |

**Limits** · The synthetic curve retains its quadratic form outside the observed interval. Real devices may enter a different regime.

## Interventions

### A. Global curvature

Fit an unregularized quadratic polynomial including linear and squared load.

### B. Linear spline continuation

Fit a cubic B-spline with five uniform knots and extend linearly beyond its terminal knot.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Only a local polynomial near the boundary.
- **B** · Holding the last fitted value constant.

</details>

## Paired observations

Simulate uniform loads, 300 training rows on [0, 1] and 120 evaluation rows on [1, 1.3]. Power equals 1 + 3x + 2x² plus normal noise of SD 0.15. Paired split seeds 17, 41, 73, 101, 137.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 1.582293558 | 0.165332932 | 0.491750731 |
| 41 | 1.328177557 | 0.162418252 | 0.374240735 |
| 73 | 1.111461256 | 0.139296899 | 0.140969097 |
| 101 | 1.244491417 | 0.16035525 | 0.182689694 |
| 137 | 1.387141091 | 0.156147506 | 0.193676533 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/tabular.py#L1404-L1443) · `tabular.py` · `outside-range` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L49)
- [Case prompt](../../../oss/data/cases.jsonl#L49) · [Answer key](../../../oss/data/answers.jsonl#L49)

---

[← oss-q048](oss-q048.md) · [All cases](../../README.md) · [oss-q050 →](oss-q050.md)

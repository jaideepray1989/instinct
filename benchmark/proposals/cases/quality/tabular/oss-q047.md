# How can a calibration curve capture a sensor’s response near saturation?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Tabular models and forecasting](README.md) · OSS experiments · `oss-q047`

## Problem

A sensor's output generally rises with concentration, then flattens near its measurement limits. A straight line fitted to calibration pairs systematically misses the ends of the operating range.

**Objective** · Minimize RMSE across unseen calibration pairs.

### Constraints

- Use concentration alone and no additional sample metadata.
- Use only the original calibration pairs. Strict monotonicity is optional.

## Measured results

With **Isotonic fit**, mean RMSE fell from 1.5543 to 1.0436. This intervention ranked first or tied for first in 3 of 5 paired observations.

**Metric** · RMSE (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Straight line | 1.554290969 | — |
| A | **Isotonic fit** · Winner | 1.043620085 | **+0.510670884** |
| B | Cubic B-spline | 1.070376322 | +0.483914647 |

**Limits** · The unconstrained smoother may reverse direction locally. RMSE alone does not enforce monotonicity.

## Interventions

### A. Isotonic fit

Fit least squares isotonic regression with clipping outside the training input range.

### B. Cubic B-spline

Fit least squares on an unpenalized cubic B-spline basis with five uniform knots.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · A constrained parametric sigmoid.
- **B** · A single global polynomial.

</details>

## Paired observations

Simulate 240 uniform concentrations on [−3, 3], responses 10 sigmoid(2.5 x) and additive standard normal error. Random 70/30 split. Paired split seeds 17, 41, 73, 101, 137.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 1.765101317 | 1.090307672 | 1.086087866 |
| 41 | 1.167025713 | 0.942395676 | 1.035389832 |
| 73 | 1.7765932 | 1.151586051 | 1.161847938 |
| 101 | 1.571715542 | 1.044371417 | 1.026799513 |
| 137 | 1.491019076 | 0.989439609 | 1.041756462 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/tabular.py#L1312-L1348) · `tabular.py` · `dose-curve` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L47)
- [Case prompt](../../../oss/data/cases.jsonl#L47) · [Answer key](../../../oss/data/answers.jsonl#L47)

---

[← oss-q046](oss-q046.md) · [All cases](../../README.md) · [oss-q048 →](oss-q048.md)

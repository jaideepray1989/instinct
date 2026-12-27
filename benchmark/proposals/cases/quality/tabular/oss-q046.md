# How should a pressure model represent bearings near the 360-degree boundary?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Tabular models and forecasting](README.md) · OSS experiments · `oss-q046`

## Problem

An instrument predicts pressure response from a single bearing expressed in degrees between zero and 360. Output changes smoothly as the instrument rotates and has an asymmetric profile. The model currently uses the degree value as one ridge feature.

**Objective** · Minimize pressure RMSE on held-out bearings.

### Constraints

- Retain ridge regression with unit penalty.
- Produce no more than twelve features from the bearing.

## Measured results

With **Two harmonics**, mean RMSE fell from 2.319 to 0.52036. This intervention ranked first or tied for first in 5 of 5 paired observations.

**Metric** · RMSE (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Raw degrees | 2.319019404 | — |
| A | **Two harmonics** · Winner | 0.520361374 | **+1.79865803** |
| B | Sectors | 0.674295174 | +1.64472423 |

**Limits** · Harmonic features span the simulated signal exactly. Sector size would matter more for discontinuous responses.

## Interventions

### A. Two harmonics

Use sine and cosine at the first and second angular frequencies.

### B. Sectors

One-hot encode twelve equal-width angular bins over the training range.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Using only the fundamental.
- **B** · Equal-frequency cuts or an ordinal bin index.

</details>

## Paired observations

Simulate 600 uniform bearings. The noiseless response is 3 cos(θ) + sin(2θ) with angles converted to radians. Add Gaussian noise of SD 0.5. Random 70/30 split. Paired split seeds 17, 41, 73, 101, 137.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 2.402605246 | 0.509124835 | 0.665565492 |
| 41 | 2.183980536 | 0.508230464 | 0.655606203 |
| 73 | 2.253744008 | 0.566291674 | 0.721747449 |
| 101 | 2.538078594 | 0.541288455 | 0.703854804 |
| 137 | 2.216688637 | 0.476871439 | 0.624701921 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/tabular.py#L1265-L1303) · `tabular.py` · `bearing` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L46)
- [Case prompt](../../../oss/data/cases.jsonl#L46) · [Answer key](../../../oss/data/answers.jsonl#L46)

---

[← oss-q045](oss-q045.md) · [All cases](../../README.md) · [oss-q047 →](oss-q047.md)

# How should a model adapt when a sensor’s relationship to the outcome reverses?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Tabular models and forecasting](README.md) · OSS experiments · `oss-q050`

## Problem

A pooled linear estimator predicts a process reading from one stable measurement and a second, noisier instrument. Its association with the outcome reverses sign between a large plant with 900 records and a small plant with 100. A new plant follows the small plant's convention but the instrument signal is weaker.

**Objective** · Minimize reading RMSE at the new plant.

### Constraints

- Use no target examples during fitting.
- Deploy a single affine regression on one or both existing measurements.

## Measured results

With **Matching site**, mean RMSE fell from 1.2874 to 0.93976. This intervention ranked first or tied for first in 4 of 5 paired observations.

**Metric** · RMSE (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Record-weighted pooled least squares | 1.28742136 | — |
| A | Site balance | 0.984322352 | +0.303099008 |
| B | **Matching site** · Winner | 0.939761316 | **+0.347660044** |
| C | Stable input only | 0.980964067 | +0.306457293 |

**Limits** · The shifting instrument is a simulated simultaneous noisy reading, available at prediction time. This is a transfer stress test.

## Interventions

### A. Site balance

Give each source plant half the total loss weight and refit one common regression.

### B. Matching site

Use only the 100 rows from the plant with matching instrument sign.

### C. Stable input only

Drop the sign-changing instrument and fit on the stable input across both plants.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Averaging coefficients of separately fitted regressions.
- **B** · Keeping any large-plant rows.
- **C** · Flipping measurements from one plant.

</details>

## Paired observations

Simulate a stable standard normal input plus an independent standard normal latent signal. Outcome is their sum plus independent noise of SD 0.2. The proxy is independent unit Gaussian noise plus a plant-specific multiple of the noiseless sum (1 and −1 in training, −0.5 in 400 test rows). Paired split seeds 17, 41, 73, 101, 137.

| Seed | Baseline | A | B | C |
|---|---:|---:|---:|---:|
| 17 | 1.219692402 | 0.910456291 | 0.854405551 | 0.898454938 |
| 41 | 1.273786045 | 0.975295909 | 0.973635359 | 0.970569032 |
| 73 | 1.31260193 | 1.030199222 | 0.973743747 | 1.020158943 |
| 101 | 1.350421303 | 0.99062955 | 0.962572022 | 0.998506582 |
| 137 | 1.280605121 | 1.01503079 | 0.934449899 | 1.017130839 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/tabular.py#L1470-L1512) · `tabular.py` · `plant-transfer` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L50)
- [Case prompt](../../../oss/data/cases.jsonl#L50) · [Answer key](../../../oss/data/answers.jsonl#L50)

---

[← oss-q049](oss-q049.md) · [All cases](../../README.md) · [q17-detector-few-labels →](../vision/q17-detector-few-labels.md)

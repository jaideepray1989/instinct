# How can a model account for differences across branches with few records?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Tabular models and forecasting](README.md) · OSS experiments · `oss-q045`

## Problem

A service network models a score as a linear function of workload. It currently pools all branches without accounting for location. Branches report persistent local offsets, yet most have fewer than ten records.

**Objective** · Minimize score RMSE on new records sampled across branches.

### Constraints

- Keep one shared workload slope.
- A branch may contribute only a constant offset. Support branches absent during training.

## Measured results

With **Penalized effects**, mean RMSE fell from 2.9635 to 2.6468. This intervention ranked first or tied for first in 4 of 5 paired observations.

**Metric** · RMSE (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Pooled workload regression | 2.963482795 | — |
| A | Fixed effects | 2.696588069 | +0.266894726 |
| B | **Penalized effects** · Winner | 2.646777231 | **+0.316705564** |

**Limits** · Unseen branches receive a zero offset. This evaluates a random record split, not transfer to entirely new branches.

## Interventions

### A. Fixed effects

Fit unpenalized branch indicators with a shared workload term.

### B. Penalized effects

Penalize branch offsets with L2 weight three while leaving slope and intercept free.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Fitting one workload slope per branch.
- **B** · Applying the same penalty to the workload slope.

</details>

## Paired observations

Simulate 1,200 workloads drawn from a standard normal. Scores equal three times workload, plus a Gaussian branch effect (SD 1.5, 140 branches) and noise (SD 2.5). Random 70/30 split. Paired split seeds 17, 41, 73, 101, 137.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 3.038615409 | 2.877809997 | 2.823238721 |
| 41 | 2.950561986 | 2.622929098 | 2.565536485 |
| 73 | 2.758224917 | 2.7637704 | 2.635383873 |
| 101 | 2.993517217 | 2.582149621 | 2.590774088 |
| 137 | 3.076494447 | 2.636281228 | 2.618952986 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/tabular.py#L1215-L1249) · `tabular.py` · `branch-effects` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L45)
- [Case prompt](../../../oss/data/cases.jsonl#L45) · [Answer key](../../../oss/data/answers.jsonl#L45)

---

[← oss-q044](oss-q044.md) · [All cases](../../README.md) · [oss-q046 →](oss-q046.md)

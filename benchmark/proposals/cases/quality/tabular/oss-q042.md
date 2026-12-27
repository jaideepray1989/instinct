# How should a claims model handle policies lasting from one day to a year?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Tabular models and forecasting](README.md) · OSS experiments · `oss-q042`

## Problem

A log-link Poisson model estimates annual claim rate from three risk factors. Training policies last anywhere from a day to a year. The target is the number of claims divided by duration in years, and every policy contributes equal loss.

**Objective** · Minimize mean Poisson deviance of annualized rates on held-out policies.

### Constraints

- Keep the log link, annualization and three predictors.
- Duration may enter training but is unavailable to the scoring model.

## Measured results

With **Long contracts only**, mean Poisson deviance fell from 3.7497 to 3.6602. This intervention ranked first or tied for first in 3 of 5 paired observations.

**Metric** · mean Poisson deviance (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Unweighted rate fit | 3.749736378 | — |
| A | Duration weights | 3.669902219 | +0.079834159 |
| B | **Long contracts only** · Winner | 3.660202968 | **+0.08953341** |

**Limits** · Short exposures create very noisy annualized labels. Evaluation still weights every policy equally.

## Interventions

### A. Duration weights

Weight each observed annualized rate by policy duration.

### B. Long contracts only

Include only policies lasting more than half a year in training.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Using the reciprocal duration.
- **B** · Downweighting short durations without removing them.

</details>

## Paired observations

Simulate 1,500 exposures log-uniform on [1/365, 1] and standard normal covariates. Poisson means are exposure times exp(−1 + 0.7 x1 − 0.6 x2). Random 70/30 split, unweighted test deviance. Paired split seeds 17, 41, 73, 101, 137.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 5.249957369 | 5.218603066 | 5.381397226 |
| 41 | 4.512145441 | 4.742212025 | 4.653302425 |
| 73 | 2.354617829 | 2.320374573 | 2.30282143 |
| 101 | 3.810715898 | 3.400431458 | 3.346935986 |
| 137 | 2.821245354 | 2.66788997 | 2.616557773 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/tabular.py#L1064-L1098) · `tabular.py` · `exposure` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L42)
- [Case prompt](../../../oss/data/cases.jsonl#L42) · [Answer key](../../../oss/data/answers.jsonl#L42)

---

[← oss-q041](oss-q041.md) · [All cases](../../README.md) · [oss-q043 →](oss-q043.md)

# Which alert threshold improves F1 when failures are rare?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Tabular models and forecasting](README.md) · OSS experiments · `oss-q040`

## Problem

A four-feature logistic classifier issues a failure alert if its probability exceeds one half. Failures account for only a few percent of examples. The operations score combines precision and recall with equal weight.

**Objective** · Maximize positive-class F1 on held-out alerts.

### Constraints

- Retain the unweighted logistic model fitted on all development rows.
- Choose one global cutoff without using test labels.

## Measured results

With **Cross-validated F1**, mean F1 rose from 0.29425 to 0.41723. This intervention ranked first or tied for first in 4 of 5 paired observations.

**Metric** · F1 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Probability cutoff of 0.5 | 0.294252896 | — |
| A | Training prevalence | 0.311374995 | +0.017122099 |
| B | **Cross-validated F1** · Winner | 0.417232969 | **+0.122980073** |

**Limits** · The operating prevalence is stationary in this simulation. Alert volumes are unconstrained.

## Interventions

### A. Training prevalence

Use the training event fraction as the probability threshold.

### B. Cross-validated F1

Choose the threshold maximizing F1 with five-fold internal validation.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Upsampling failures or changing the training objective.
- **B** · Optimizing training-set F1 on in-sample scores.

</details>

## Paired observations

Simulate 2,400 standard normal feature rows and binary events with log odds −4.5 + 1.8 x1 − x2. Random 70/30 split. Threshold tuning is confined to training. Paired split seeds 17, 41, 73, 101, 137.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 0.285714286 | 0.282926829 | 0.329896907 |
| 41 | 0.217391304 | 0.303797468 | 0.444444444 |
| 73 | 0.256410256 | 0.29787234 | 0.422535211 |
| 101 | 0.295081967 | 0.363636364 | 0.504672897 |
| 137 | 0.416666667 | 0.308641975 | 0.384615385 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/tabular.py#L949-L983) · `tabular.py` · `alarm-cutoff` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L40)
- [Case prompt](../../../oss/data/cases.jsonl#L40) · [Answer key](../../../oss/data/answers.jsonl#L40)

---

[← oss-q039](oss-q039.md) · [All cases](../../README.md) · [oss-q041 →](oss-q041.md)

# How can a model estimate the 90th percentile of annual disease progression?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Tabular models and forecasting](README.md) · OSS experiments · `oss-q037`

## Problem

An analysis needs the conditional 90th percentile of annual progression given ten baseline measurements. A plain ridge regression currently returns its point estimate for every requested percentile.

**Objective** · Minimize held-out pinball loss at the 90th percentile.

### Constraints

- Use the same ten predictors without more labels.
- Fit directly on observed progression units.

## Measured results

With **Linear quantile**, mean 90th percentile pinball loss fell from 22.635 to 10.293. This intervention ranked first or tied for first in 4 of 5 paired observations.

**Metric** · 90th percentile pinball loss (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Ridge conditional mean proxy | 22.634750524 | — |
| A | **Linear quantile** · Winner | 10.292771136 | **+12.341979388** |
| B | Boosted quantile | 10.645111072 | +11.989639452 |

**Limits** · Lower pinball loss does not imply that every demographic subgroup attains 90% coverage.

## Interventions

### A. Linear quantile

Minimize 0.9 quantile loss for an unpenalized affine predictor.

### B. Boosted quantile

Fit gradient boosted regression trees with 0.9 quantile loss.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Adding a common residual offset to a mean fit.
- **B** · Estimating a percentile over the predictions of ordinary bagged trees.

</details>

## Paired observations

scikit-learn Diabetes, raw features, random 70/30 split. Paired split seeds 17, 41, 73, 101, 137.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 22.081047069 | 9.867651582 | 10.769840424 |
| 41 | 23.83963552 | 10.657776862 | 9.72771874 |
| 73 | 23.613427887 | 10.481515342 | 11.529652872 |
| 101 | 20.910101571 | 10.235580535 | 10.553977087 |
| 137 | 22.729540574 | 10.221331359 | 10.644366235 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/tabular.py#L799-L832) · `tabular.py` · `upper-tail` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L37)
- [Case prompt](../../../oss/data/cases.jsonl#L37) · [Answer key](../../../oss/data/answers.jsonl#L37)

---

[← oss-q036](oss-q036.md) · [All cases](../../README.md) · [oss-q038 →](oss-q038.md)

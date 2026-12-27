# How can recent sales predict tomorrow’s bestsellers as demand shifts?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Recommender systems](README.md) · OSS experiments · `oss-q014`

## Problem

A daily storefront orders 80 products per market by sales over the previous 30 days. Demand shifts across campaigns and daily counts are sparse. The goal is to surface products that will sell more than three units tomorrow.

**Objective** · Maximize NDCG@10 against the products selling more than three units the next day.

### Constraints

- Use only the 30 observed daily counts, without campaign dates.
- Apply a common rule to all products and markets.

## Measured results

With **Exponential weighting**, mean NDCG@10 rose from 0.23997 to 0.71533. This intervention ranked first or tied for first in 5 of 5 paired observations.

**Metric** · NDCG@10 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Total units over the full window | 0.239966853 | — |
| A | Latest day | 0.677415454 | +0.437448601 |
| B | **Exponential weighting** · Winner | 0.715326129 | **+0.475359276** |

**Limits** · One abrupt shift favors methods that adapt to recent data. Tomorrow has the new demand regime.

## Interventions

### A. Latest day

Rank by yesterday's unit count alone.

### B. Exponential weighting

Use a weighted average with a factor of 0.8 per day of age.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Combine several recent days or include longer-term counts.
- **B** · A fixed recent window or linear age discount.

</details>

## Paired observations

Synthetic simulation with paired NumPy seeds (38, 430, 1957, 2004, 6619). 100 markets, Poisson sales with lognormal rates redrawn after day 24. Binary target on independent day 31. All alternatives see the same draw. Rank ties use ascending candidate index.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 38 | 0.253945475 | 0.682758454 | 0.727010352 |
| 430 | 0.233282057 | 0.680582641 | 0.715777025 |
| 1957 | 0.228907918 | 0.652943023 | 0.696080882 |
| 2004 | 0.233847932 | 0.689903037 | 0.723269697 |
| 6619 | 0.249850882 | 0.680890116 | 0.714492691 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/ranking.py#L889-L921) · `ranking.py` · `trend` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L14)
- [Case prompt](../../../oss/data/cases.jsonl#L14) · [Answer key](../../../oss/data/answers.jsonl#L14)

---

[← q32-two-tower-easy-negatives](q32-two-tower-easy-negatives.md) · [All cases](../../README.md) · [oss-q015 →](oss-q015.md)

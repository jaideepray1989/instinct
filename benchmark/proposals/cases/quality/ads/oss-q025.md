# How should an offer ranker compare price with a shopper’s budget?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Ads and click prediction](README.md) · OSS experiments · `oss-q025`

## Problem

A linear logistic model ranks offers using price, shopper budget and a quality score. Shoppers tend to consider offers in their own price segment, even when cheaper ones exist.

**Objective** · Maximize NDCG@10 for each shopper’s ten highest-probability offers.

### Constraints

- Add one scalar feature from price and budget without changing the estimator.
- Keep all 70 offers, the click labels and the existing three features.

## Measured results

With **Absolute gap**, mean NDCG@10 rose from 0.51343 to 0.99656. This intervention ranked first or tied for first in 5 of 5 paired observations.

**Metric** · NDCG@10 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Additive logistic regression | 0.513431897 | — |
| A | Cross term | 0.76909506 | +0.255663163 |
| B | **Absolute gap** · Winner | 0.996561844 | **+0.483129947** |

**Limits** · One feature matches the simulated response function directly. The hidden probabilities are for evaluation only.

## Interventions

### A. Cross term

Add the product of price and budget.

### B. Absolute gap

Add the absolute difference between offer price and budget.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Use a distance, ratio or category match.
- **B** · A signed difference or distance on only the over-budget side.

</details>

## Paired observations

Synthetic simulation with paired NumPy seeds (38, 430, 1957, 2004, 6619). 600 training and 200 separate evaluation shoppers. Uniform prices and budgets, Gaussian quality. Click logits equal quality minus six times absolute gap. Label the ten highest-probability offers per evaluation shopper. All alternatives see the same draw. Rank ties use ascending candidate index.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 38 | 0.52085105 | 0.761146303 | 0.998091376 |
| 430 | 0.519303367 | 0.775071395 | 0.997773272 |
| 1957 | 0.504580415 | 0.759622517 | 0.996818961 |
| 2004 | 0.496870119 | 0.779419081 | 0.995215274 |
| 6619 | 0.525554535 | 0.770216004 | 0.994910337 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/ranking.py#L1255-L1286) · `ranking.py` · `price` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L25)
- [Case prompt](../../../oss/data/cases.jsonl#L25) · [Answer key](../../../oss/data/answers.jsonl#L25)

---

[← oss-q018](oss-q018.md) · [All cases](../../README.md) · [q04-reranker-distillation →](../search/q04-reranker-distillation.md)

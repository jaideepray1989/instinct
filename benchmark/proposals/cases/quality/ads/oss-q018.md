# How can a ranker estimate click rates if every offer gets equal exposure?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Ads and click prediction](README.md) · OSS experiments · `oss-q018`

## Problem

A dashboard sorts offers by total clicks despite different numbers of impressions. The next traffic window will give equal exposure to every offer within a market.

**Objective** · Maximize NDCG@10 for the ten most clicked offers per market in the equal-traffic window.

### Constraints

- Use only aggregate clicks and impressions for each offer.
- Retain all candidates. Do not collect extra impressions.

## Measured results

With **Empirical rate**, mean NDCG@10 rose from 0.55984 to 0.83634. This intervention ranked first or tied for first in 5 of 5 paired observations.

**Metric** · NDCG@10 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Order by raw click totals | 0.559836741 | — |
| A | **Empirical rate** · Winner | 0.836337777 | **+0.276501036** |
| B | Prior smoothing | 0.825062156 | +0.265225415 |

**Limits** · Traffic volume is independent of true rate. This does not address selection into exposure.

## Interventions

### A. Empirical rate

Divide observed clicks by impressions with no pseudocounts.

### B. Prior smoothing

Rank by (clicks + 10) divided by (impressions + 70).

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Smooth with a prior or use a confidence bound.
- **B** · A raw ratio or a lower posterior quantile.

</details>

## Paired observations

Synthetic simulation with paired NumPy seeds (38, 430, 1957, 2004, 6619). 200 markets with 140 offers, Beta(2,12) probabilities, 20–600 impressions each. Positives are the ten largest click totals in a separate 500-impression window per offer. All alternatives see the same draw. Rank ties use ascending candidate index.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 38 | 0.547154844 | 0.837615408 | 0.822112194 |
| 430 | 0.556085394 | 0.842868458 | 0.831072649 |
| 1957 | 0.559373093 | 0.823283628 | 0.819685206 |
| 2004 | 0.565272224 | 0.835988781 | 0.819940577 |
| 6619 | 0.57129815 | 0.841932609 | 0.832500155 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/ranking.py#L1022-L1053) · `ranking.py` · `exposure` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L18)
- [Case prompt](../../../oss/data/cases.jsonl#L18) · [Answer key](../../../oss/data/answers.jsonl#L18)

---

[← q36-ads-compressed-history](q36-ads-compressed-history.md) · [All cases](../../README.md) · [oss-q025 →](oss-q025.md)

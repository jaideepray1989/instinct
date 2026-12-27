# How can a recommender find related products in short and long browsing sessions?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Recommender systems](README.md) · OSS experiments · `oss-q024`

## Problem

An item-to-item recommender ranks other products by how often they occur in the same session. The logs mix small focused baskets with long browsing sessions that touch many popular products.

**Objective** · Maximize NDCG@10 for retrieving products in the same hidden category as the source.

### Constraints

- Use binary session membership. Exclude the source product.
- Do not use taxonomy labels to construct the index.

## Measured results

With **Inverse size**, mean NDCG@10 rose from 0.29782 to 0.98793. This intervention ranked first or tied for first in 5 of 5 paired observations.

**Metric** · NDCG@10 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Raw shared session counts | 0.29781518 | — |
| A | **Inverse size** · Winner | 0.987933611 | **+0.690118431** |
| B | Incidence cosine | 0.405086827 | +0.107271647 |

**Limits** · The workload deliberately mixes broad and focused sessions. Group similarity is a proxy for recommendation usefulness.

## Interventions

### A. Inverse size

Weight every pair contribution by the reciprocal of the number of items in its session.

### B. Incidence cosine

Normalize the two item incidence columns to unit length before their dot product.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Normalize by product popularity or by the number of pairs.
- **B** · Scale session rows or compute Jaccard overlap.

</details>

## Paired observations

Synthetic simulation with paired NumPy seeds (38, 430, 1957, 2004, 6619). 180 products in 12 equal hidden groups. Build from 750 within-group baskets and 250 broad sessions with unequal exposure. For every product its 14 peers are relevant. All alternatives see the same draw. Rank ties use ascending candidate index.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 38 | 0.296366913 | 0.987555663 | 0.379621011 |
| 430 | 0.294848536 | 0.982730848 | 0.433086297 |
| 1957 | 0.314562495 | 0.993298326 | 0.433846407 |
| 2004 | 0.282928607 | 0.98558652 | 0.388310643 |
| 6619 | 0.300369349 | 0.990496701 | 0.390569778 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/ranking.py#L1222-L1253) · `ranking.py` · `baskets` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L24)
- [Case prompt](../../../oss/data/cases.jsonl#L24) · [Answer key](../../../oss/data/answers.jsonl#L24)

---

[← oss-q022](oss-q022.md) · [All cases](../../README.md) · [q01-ads-cvr-mixed-features →](../ads/q01-ads-cvr-mixed-features.md)

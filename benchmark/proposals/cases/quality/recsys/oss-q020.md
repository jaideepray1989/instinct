# How can a recommender rank new products from catalog metadata alone?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Recommender systems](README.md) · OSS experiments · `oss-q020`

## Problem

A recommender has 12-dimensional collaborative factors for existing products. New products have only 18 metadata features. Each new item currently copies the factor of its closest warm item by metadata cosine.

**Objective** · Maximize NDCG@10 for the ten new products with highest true user affinity.

### Constraints

- Learn from warm items only. Keep user factors fixed.
- Rank only new items by dot product in the existing factor space.

## Measured results

With **Ridge map**, mean NDCG@10 rose from 0.3306 to 0.85104. This intervention ranked first or tied for first in 5 of 5 paired observations.

**Metric** · NDCG@10 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Nearest metadata neighbor | 0.330597288 | — |
| A | Local average | 0.600951912 | +0.270354624 |
| B | **Ridge map** · Winner | 0.851044858 | **+0.52044757** |

**Limits** · The synthetic relationship is linear plus noise. The comparison does not cover domain shift between warm and cold items.

## Interventions

### A. Local average

Average vectors of the ten nearest warm items by metadata cosine.

### B. Ridge map

Fit multi-output linear ridge regression with alpha 10 from raw metadata to warm item vectors.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Use a similarity-weighted mean or train a parametric map.
- **B** · Estimate scores directly per user or fit a nonlinear embedding.

</details>

## Paired observations

Synthetic simulation with paired NumPy seeds (38, 430, 1957, 2004, 6619). Train on 450 items, hold out 150. Random linear projection plus Gaussian residual generates factors. For 200 users label the true top ten cold items. All alternatives see the same draw. Rank ties use ascending candidate index.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 38 | 0.304311212 | 0.601661938 | 0.849158665 |
| 430 | 0.319933907 | 0.611624791 | 0.848166537 |
| 1957 | 0.33106346 | 0.613701398 | 0.852962116 |
| 2004 | 0.346519564 | 0.589914413 | 0.859288376 |
| 6619 | 0.3511583 | 0.587857017 | 0.845648593 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/ranking.py#L1089-L1120) · `ranking.py` · `cold` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L20)
- [Case prompt](../../../oss/data/cases.jsonl#L20) · [Answer key](../../../oss/data/answers.jsonl#L20)

---

[← oss-q019](oss-q019.md) · [All cases](../../README.md) · [oss-q022 →](oss-q022.md)

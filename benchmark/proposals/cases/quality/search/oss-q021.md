# How should a retriever score a passage when only a few words match the query?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Search and reranking](README.md) · OSS experiments · `oss-q021`

## Problem

A retriever compares normalized mean vectors for three-token queries and eight-token passages. Only some passage tokens address the query, and each token already has a unit embedding.

**Objective** · Maximize NDCG@10 for finding the single relevant passage per query.

### Constraints

- Keep the 32-dimensional token encoder and return a single ranking.
- Score all 200 passages per query without training.

## Measured results

With **Per-query-token maxima**, mean NDCG@10 rose from 0.25565 to 0.79048. This intervention ranked first or tied for first in 5 of 5 paired observations.

**Metric** · NDCG@10 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Cosine of the mean query and passage vectors | 0.255652161 | — |
| A | **Per-query-token maxima** · Winner | 0.790480194 | **+0.534828033** |
| B | Best pair | 0.546461363 | +0.290809202 |

**Limits** · All three query terms originate in the relevant passage. Cost of storing and comparing tokens is excluded.

## Interventions

### A. Per-query-token maxima

For each query token take its best passage token dot product, then sum over the query.

### B. Best pair

Use the largest single cosine across all query and passage token pairs.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Use a single global maximum or reverse the direction of reduction.
- **B** · Aggregate multiple token matches.

</details>

## Paired observations

Synthetic simulation with paired NumPy seeds (38, 430, 1957, 2004, 6619). 360 queries from three distinct positions of a random target passage with independent Gaussian noise SD 0.36 followed by normalization. Only the generating passage is relevant. All alternatives see the same draw. Rank ties use ascending candidate index.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 38 | 0.257147906 | 0.773467781 | 0.535712483 |
| 430 | 0.250271549 | 0.802968233 | 0.53849746 |
| 1957 | 0.26776601 | 0.794957578 | 0.547152808 |
| 2004 | 0.258781659 | 0.780280453 | 0.561633395 |
| 6619 | 0.24429368 | 0.800726925 | 0.549310668 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/ranking.py#L1122-L1153) · `ranking.py` · `late` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L21)
- [Case prompt](../../../oss/data/cases.jsonl#L21) · [Answer key](../../../oss/data/answers.jsonl#L21)

---

[← oss-q013](oss-q013.md) · [All cases](../../README.md) · [oss-q023 →](oss-q023.md)

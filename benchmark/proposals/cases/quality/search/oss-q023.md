# How can vector search recover near neighbors across index cell boundaries?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Search and reranking](README.md) · OSS experiments · `oss-q023`

## Problem

A cosine search index assigns each document to its closest unit pivot. Each query visits its nearest pivot and reranks retrieved documents by exact cosine. Some neighbors straddle cell boundaries.

**Objective** · Maximize NDCG@10 against the exact ten nearest neighbors.

### Constraints

- Keep the 32 pivots and original embeddings fixed.
- At most double posting memberships or double queried cells. Deduplicate before scoring.

## Measured results

With **Two probes**, mean NDCG@10 rose from 0.3033 to 0.45461. This intervention ranked first or tied for first in 4 of 5 paired observations.

**Metric** · NDCG@10 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | One index cell per document and per query | 0.303296213 | — |
| A | Index replication | 0.444830298 | +0.141534085 |
| B | **Two probes** · Winner | 0.454605504 | **+0.151309291** |

**Limits** · Random pivots are not trained centroids. Replication and probing trade storage and reads differently.

## Interventions

### A. Index replication

Assign each document to its two closest pivots, leaving one probe per query.

### B. Two probes

Query both nearest pivots while storing each document in one cell.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Expand query probes or duplicate documents within one posting list.
- **B** · Replicate documents in the index or select the second route by graph traversal.

</details>

## Paired observations

Synthetic simulation with paired NumPy seeds (38, 430, 1957, 2004, 6619). 800 documents and 240 queries drawn independently on a 20-D unit sphere with 32 random unit pivots. Positives come from exhaustive cosine search. Unretrieved slots earn zero. All alternatives see the same draw. Rank ties use ascending candidate index.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 38 | 0.305709756 | 0.446703626 | 0.450070384 |
| 430 | 0.303743175 | 0.441905336 | 0.460578143 |
| 1957 | 0.319005572 | 0.447572715 | 0.468116948 |
| 2004 | 0.289047246 | 0.452860341 | 0.443042014 |
| 6619 | 0.298975317 | 0.435109472 | 0.45122003 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/ranking.py#L1189-L1220) · `ranking.py` · `probes` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L23)
- [Case prompt](../../../oss/data/cases.jsonl#L23) · [Answer key](../../../oss/data/answers.jsonl#L23)

---

[← oss-q021](oss-q021.md) · [All cases](../../README.md) · [oss-q026 →](oss-q026.md)

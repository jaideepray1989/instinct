# Which training negatives help a reranker reject misleading keyword matches?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Search and reranking](README.md) · OSS experiments · `oss-q026`

## Problem

Two signals measure lexical and semantic affinity. A logistic reranker trains on one relevant passage and four random background negatives per query. Deployment shortlists contain lexical lookalikes that rarely occur in the background pool.

**Objective** · Maximize NDCG@10 for finding the relevant passage within each eleven-item shortlist.

### Constraints

- Keep both features and the logistic model. Choose four distinct labeled negatives per training query.
- Training offers ten lexical competitors and fifty ordinary negatives per query. Do not change evaluation shortlists.

## Measured results

With **Full uniform sampling**, mean NDCG@10 rose from 0.62183 to 0.79223. This intervention ranked first or tied for first in 5 of 5 paired observations.

**Metric** · NDCG@10 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Uniform draws from ordinary negatives only | 0.62182999 | — |
| A | Highest lexical negatives | 0.758586604 | +0.136756614 |
| B | **Full uniform sampling** · Winner | 0.792232587 | **+0.170402597** |

**Limits** · Lexical scores share the same distribution for positives and lexical competitors. Hard mining can create a new shift.

## Interventions

### A. Highest lexical negatives

Take the four largest lexical scores among all negatives.

### B. Full uniform sampling

Choose four uniformly without replacement from all sixty negatives.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Random negatives from a predefined lexical pool or semantic hard mining.
- **B** · Enforce a quota of lexical examples or sample by rank.

</details>

## Paired observations

Synthetic simulation with paired NumPy seeds (38, 430, 1957, 2004, 6619). 1,200 train and 400 test queries with independent Gaussian features. Positives and ten competitors have lexical shift +4, positives alone have semantic shift +2. Rank those eleven candidates at test. All alternatives see the same draw. Rank ties use ascending candidate index.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 38 | 0.608051865 | 0.75422096 | 0.791774331 |
| 430 | 0.615564748 | 0.760200953 | 0.780956079 |
| 1957 | 0.621269333 | 0.750784118 | 0.788728451 |
| 2004 | 0.624024715 | 0.759653529 | 0.804442913 |
| 6619 | 0.640239289 | 0.768073459 | 0.795261163 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/ranking.py#L1288-L1320) · `ranking.py` · `negatives` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L26)
- [Case prompt](../../../oss/data/cases.jsonl#L26) · [Answer key](../../../oss/data/answers.jsonl#L26)

---

[← oss-q023](oss-q023.md) · [All cases](../../README.md) · [q07-tabular-foundation-regression →](../tabular/q07-tabular-foundation-regression.md)

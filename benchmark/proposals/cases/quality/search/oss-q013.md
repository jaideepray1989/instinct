# How should a code search tool route queries across five repositories?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Search and reranking](README.md) · OSS experiments · `oss-q013`

## Problem

Five codebases share a support tool. It routes a query to the single closest repository by cosine to its normalized mean code vector, then ranks its 14 source chunks by MiniLM cosine.

**Objective** · Maximize mean binary NDCG@3, giving each repository equal weight.

### Constraints

- Reuse the five centroids and existing 70 chunk vectors.
- Do not supply repository hints. Return exactly three results.

## Measured results

With **Global search**, mean NDCG@3 rose from 0.34361 to 0.44089. This intervention ranked first or tied for first in 3 of 5 paired observations.

**Metric** · NDCG@3 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Nearest centroid then within-repository ranking | 0.343609352 | — |
| A | **Global search** · Winner | 0.440892845 | **+0.097283493** |
| B | Two routes | 0.386558115 | +0.042948763 |
| C | Soft prior | 0.426615734 | +0.083006382 |

**Limits** · Only the originating codebase has labeled positives. Other repositories may have useful unjudged answers.

## Interventions

### A. Global search

Rank all 70 chunks by query similarity alone.

### B. Two routes

Take both nearest centroids and rank their combined chunks by cosine.

### C. Soft prior

Rank every chunk by its cosine plus half the cosine of its repository centroid.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Apply a repository-specific bonus or restrict the pool.
- **B** · Return separate quotas or mix in centroid scores.
- **C** · Prune repositories before scoring or use an unweighted sum.

</details>

## Paired observations

Real ModelGrove fixtures in modelgrove/assets. 100 issue titles and authored probes from colbert, onerec, pygaggle, rqvae, splade, in order. Each required playbook earns binary gain. Within-repository experiments keep only positive scores. Pooling ranks all eligible documents. Ties use repository order then ID. TF-IDF uses scikit-learn defaults unless specified, fitted to the documents only. MiniLM uses cached vectors.

| Repository | Baseline | A | B | C |
|---|---:|---:|---:|---:|
| colbert | 0.239713892 | 0.413818101 | 0.333733578 | 0.401915396 |
| onerec | 0.399743517 | 0.435676749 | 0.435676749 | 0.453084009 |
| pygaggle | 0.328467927 | 0.473085213 | 0.409090909 | 0.470782915 |
| rqvae | 0.378379825 | 0.367285419 | 0.353350255 | 0.353350255 |
| splade | 0.3717416 | 0.514598743 | 0.400939085 | 0.453946094 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/ranking.py#L628-L661) · `ranking.py` · `pool` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L13)
- [Case prompt](../../../oss/data/cases.jsonl#L13) · [Answer key](../../../oss/data/answers.jsonl#L13)

---

[← oss-q012](oss-q012.md) · [All cases](../../README.md) · [oss-q021 →](oss-q021.md)

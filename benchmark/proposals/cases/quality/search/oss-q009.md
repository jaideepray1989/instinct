# How much weight should repeated names carry in code search?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Search and reranking](README.md) · OSS experiments · `oss-q009`

## Problem

A code search tool ranks bags of tokens from linked source spans using TF-IDF cosine. A helper name can occur dozens of times in one implementation.

**Objective** · Maximize mean binary NDCG@3, giving each repository equal weight.

### Constraints

- Keep source spans, the default word analyzer and smoothed inverse document frequency.
- Use one term-frequency transform on both queries and code.

## Measured results

With **Sublinear TF**, mean NDCG@3 rose from 0.50017 to 0.53957. This intervention ranked first or tied for first in 4 of 5 paired observations.

**Metric** · NDCG@3 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Linear term counts | 0.50017051 | — |
| A | **Sublinear TF** · Winner | 0.539571303 | **+0.039400793** |
| B | Boolean TF | 0.526283233 | +0.026112723 |

**Limits** · The cache already tokenizes code. No inference about parsing or ordering follows from these bags.

## Interventions

### A. Sublinear TF

Replace positive counts by one plus their natural log.

### B. Boolean TF

Use binary presence instead of counts before applying IDF.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Cap at one or apply the log to document frequency.
- **B** · Remove IDF or use a logarithm.

</details>

## Paired observations

Real ModelGrove fixtures in modelgrove/assets. 100 issue titles and authored probes from colbert, onerec, pygaggle, rqvae, splade, in order. Each required playbook earns binary gain. Within-repository experiments keep only positive scores. Pooling ranks all eligible documents. Ties use repository order then ID. TF-IDF uses scikit-learn defaults unless specified, fitted to the documents only. MiniLM uses cached vectors.

| Repository | Baseline | A | B |
|---|---:|---:|---:|
| colbert | 0.531789221 | 0.550867438 | 0.543006225 |
| onerec | 0.571204403 | 0.676517499 | 0.63072022 |
| pygaggle | 0.47443197 | 0.518539758 | 0.479036565 |
| rqvae | 0.441565831 | 0.473893511 | 0.442374129 |
| splade | 0.481861126 | 0.478038306 | 0.536279024 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/ranking.py#L477-L504) · `ranking.py` · `tf` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L9)
- [Case prompt](../../../oss/data/cases.jsonl#L9) · [Answer key](../../../oss/data/answers.jsonl#L9)

---

[← oss-q008](oss-q008.md) · [All cases](../../README.md) · [oss-q010 →](oss-q010.md)

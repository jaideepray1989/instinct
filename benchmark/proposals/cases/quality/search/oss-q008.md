# How should search match support queries that mix prose and code identifiers?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Search and reranking](README.md) · OSS experiments · `oss-q008`

## Problem

Support queries mix natural language with short technical identifiers. A lowercase word TF-IDF index searches the question, answer, action and check of each playbook together.

**Objective** · Maximize mean binary NDCG@3, giving each repository equal weight.

### Constraints

- Change only the text analyzer for documents and queries.
- Use cosine similarity. Do not add metadata or expand queries.

## Measured results

With **Character fragments**, mean NDCG@3 rose from 0.56836 to 0.69595. This intervention ranked first or tied for first in 4 of 5 paired observations.

**Metric** · NDCG@3 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Default word unigrams without a stop list | 0.568357544 | — |
| A | Function-word filtering | 0.641710431 | +0.073352887 |
| B | **Character fragments** · Winner | 0.695948692 | **+0.127591148** |

**Limits** · Character features change the vocabulary size. Index memory is outside this score.

## Interventions

### A. Function-word filtering

Remove the scikit-learn English stop words before computing word TF-IDF.

### B. Character fragments

Use word-boundary character n-grams of lengths 3 through 5 in place of word features.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Filter terms by corpus frequency or keep character features.
- **B** · Use bigrams of words or character n-grams across whitespace.

</details>

## Paired observations

Real ModelGrove fixtures in modelgrove/assets. 100 issue titles and authored probes from colbert, onerec, pygaggle, rqvae, splade, in order. Each required playbook earns binary gain. Within-repository experiments keep only positive scores. Pooling ranks all eligible documents. Ties use repository order then ID. TF-IDF uses scikit-learn defaults unless specified, fitted to the documents only. MiniLM uses cached vectors.

| Repository | Baseline | A | B |
|---|---:|---:|---:|
| colbert | 0.622698312 | 0.621081715 | 0.752302297 |
| onerec | 0.576923077 | 0.660270656 | 0.549693475 |
| pygaggle | 0.472276915 | 0.614714501 | 0.659360748 |
| rqvae | 0.486212078 | 0.571978115 | 0.730260726 |
| splade | 0.68367734 | 0.740507169 | 0.788126216 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/ranking.py#L448-L475) · `ranking.py` · `analyzer` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L8)
- [Case prompt](../../../oss/data/cases.jsonl#L8) · [Answer key](../../../oss/data/answers.jsonl#L8)

---

[← oss-q007](oss-q007.md) · [All cases](../../README.md) · [oss-q009 →](oss-q009.md)

# What should a playbook index include beyond the question?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Search and reranking](README.md) · OSS experiments · `oss-q007`

## Problem

Each repository has 14 playbooks. A TF-IDF cosine index of their short questions must answer technical support queries. There is room to add one section of each playbook.

**Objective** · Maximize mean binary NDCG@3, giving each repository equal weight.

### Constraints

- Keep the tokenizer, IDF weighting and cosine scorer fixed.
- Use only the playbook's own fields. Return up to three hits.

## Measured results

With **Explanation**, mean NDCG@3 rose from 0.41468 to 0.54033. This intervention ranked first or tied for first in 4 of 5 paired observations.

**Metric** · NDCG@3 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Index the question alone | 0.414680555 | — |
| A | **Explanation** · Winner | 0.540334335 | **+0.12565378** |
| B | Procedure | 0.531791682 | +0.117111127 |

**Limits** · Field lengths vary. Gains can reflect new vocabulary or changed length normalization.

## Interventions

### A. Explanation

Append the answer to the question before vectorization.

### B. Procedure

Append both action and check fields to the question.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Append the validation steps or external documentation.
- **B** · Include the explanatory answer as well.

</details>

## Paired observations

Real ModelGrove fixtures in modelgrove/assets. 100 issue titles and authored probes from colbert, onerec, pygaggle, rqvae, splade, in order. Each required playbook earns binary gain. Within-repository experiments keep only positive scores. Pooling ranks all eligible documents. Ties use repository order then ID. TF-IDF uses scikit-learn defaults unless specified, fitted to the documents only. MiniLM uses cached vectors.

| Repository | Baseline | A | B |
|---|---:|---:|---:|
| colbert | 0.451974537 | 0.530980923 | 0.606608092 |
| onerec | 0.51740726 | 0.558604577 | 0.50870363 |
| pygaggle | 0.338338173 | 0.489861133 | 0.473085213 |
| rqvae | 0.283821679 | 0.489861133 | 0.476734268 |
| splade | 0.481861126 | 0.632363908 | 0.593827206 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/ranking.py#L419-L446) · `ranking.py` · `fields` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L7)
- [Case prompt](../../../oss/data/cases.jsonl#L7) · [Answer key](../../../oss/data/answers.jsonl#L7)

---

[← q29-product-query-expansion](q29-product-query-expansion.md) · [All cases](../../README.md) · [oss-q008 →](oss-q008.md)

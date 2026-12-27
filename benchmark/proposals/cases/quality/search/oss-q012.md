# How can search distinguish playbooks that share a parent topic?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Search and reranking](README.md) · OSS experiments · `oss-q012`

## Problem

An assistant represents each playbook by its parent topic questions, using TF-IDF cosine. Children of the same topic frequently tie. You have room for one separate child-level index.

**Objective** · Maximize mean binary NDCG@3, giving each repository equal weight.

### Constraints

- Average the current route score and one new TF-IDF cosine with equal weight.
- Keep the routing links and all candidate playbooks.

## Measured results

With **Playbook questions**, mean NDCG@3 rose from 0.22634 to 0.4199. This intervention ranked first or tied for first in 3 of 5 paired observations.

**Metric** · NDCG@3 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Parent questions alone | 0.226342579 | — |
| A | **Playbook questions** · Winner | 0.419900305 | **+0.193557726** |
| B | Evidence claims | 0.415902538 | +0.189559959 |

**Limits** · The parent-only control is sensitive to tie order. The links are manually curated.

## Interventions

### A. Playbook questions

Use the playbook's own question as the second indexed text.

### B. Evidence claims

Use the concatenated claims from the child's linked evidence cards in the second index.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Add its answer or concatenate directly onto the parent.
- **B** · Use linked titles or source tokens alone.

</details>

## Paired observations

Real ModelGrove fixtures in modelgrove/assets. 100 issue titles and authored probes from colbert, onerec, pygaggle, rqvae, splade, in order. Each required playbook earns binary gain. Within-repository experiments keep only positive scores. Pooling ranks all eligible documents. Ties use repository order then ID. TF-IDF uses scikit-learn defaults unless specified, fitted to the documents only. MiniLM uses cached vectors.

| Repository | Baseline | A | B |
|---|---:|---:|---:|
| colbert | 0.271503112 | 0.466448159 | 0.428977425 |
| onerec | 0.193675582 | 0.423076923 | 0.467713785 |
| pygaggle | 0.302214196 | 0.448863941 | 0.441418589 |
| rqvae | 0.191418589 | 0.33238682 | 0.385825177 |
| splade | 0.172901417 | 0.428725682 | 0.355577715 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/ranking.py#L599-L626) · `ranking.py` · `routing` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L12)
- [Case prompt](../../../oss/data/cases.jsonl#L12) · [Answer key](../../../oss/data/answers.jsonl#L12)

---

[← oss-q011](oss-q011.md) · [All cases](../../README.md) · [oss-q013 →](oss-q013.md)

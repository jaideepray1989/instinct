# Which evidence field helps users find code by describing its behavior?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Search and reranking](README.md) · OSS experiments · `oss-q010`

## Problem

Each index row contains a bag of tokens from source spans. Natural-language queries often describe behavior without naming a function. Linked evidence records can supply one extra field.

**Objective** · Maximize mean binary NDCG@3, giving each repository equal weight.

### Constraints

- Concatenate the new text with the code before fitting the word TF-IDF index.
- Use cosine scoring and leave the query unchanged.

## Measured results

With **Evidence assertions**, mean NDCG@3 rose from 0.50017 to 0.56081. This intervention ranked first or tied for first in 4 of 5 paired observations.

**Metric** · NDCG@3 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Source tokens only | 0.50017051 | — |
| A | Evidence headings | 0.537107411 | +0.036936901 |
| B | Repository paths | 0.50017051 | 0 |
| C | **Evidence assertions** · Winner | 0.560807087 | **+0.060636577** |

**Limits** · Manually written cards can share language with authored queries. Claims and titles have different lengths.

## Interventions

### A. Evidence headings

Append all linked evidence titles to the source text.

### B. Repository paths

Append the file path from each cited span.

### C. Evidence assertions

Append each linked card's claim to the source text.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Append the full evidence claims.
- **B** · Index line numbers or extract more code from the file.
- **C** · Add only titles or constraints on the claims.

</details>

## Paired observations

Real ModelGrove fixtures in modelgrove/assets. 100 issue titles and authored probes from colbert, onerec, pygaggle, rqvae, splade, in order. Each required playbook earns binary gain. Within-repository experiments keep only positive scores. Pooling ranks all eligible documents. Ties use repository order then ID. TF-IDF uses scikit-learn defaults unless specified, fitted to the documents only. MiniLM uses cached vectors.

| Repository | Baseline | A | B | C |
|---|---:|---:|---:|---:|
| colbert | 0.531789221 | 0.59064047 | 0.531789221 | 0.589146471 |
| onerec | 0.571204403 | 0.652934915 | 0.571204403 | 0.659110239 |
| pygaggle | 0.47443197 | 0.470097214 | 0.47443197 | 0.475240269 |
| rqvae | 0.441565831 | 0.454006995 | 0.441565831 | 0.525837868 |
| splade | 0.481861126 | 0.517857462 | 0.481861126 | 0.554700586 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/ranking.py#L506-L539) · `ranking.py` · `enrich` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L10)
- [Case prompt](../../../oss/data/cases.jsonl#L10) · [Answer key](../../../oss/data/answers.jsonl#L10)

---

[← oss-q009](oss-q009.md) · [All cases](../../README.md) · [oss-q011 →](oss-q011.md)

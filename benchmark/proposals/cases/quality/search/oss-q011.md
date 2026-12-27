# How can code search preserve relevance with just 384 bits per embedding?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Search and reranking](README.md) · OSS experiments · `oss-q011`

## Problem

Source chunks and queries have 384-dimensional unit MiniLM embeddings. A document cache currently stores the first twelve coordinates as 32-bit floats, normalizing that slice for scoring.

**Objective** · Maximize mean binary NDCG@3, giving each repository equal weight.

### Constraints

- Spend at most 384 payload bits per code vector. Use no per-vector side data.
- Keep full precision on the query side and rank by dot product. No fitting on relevance labels.

## Measured results

With **Sign code**, mean NDCG@3 rose from 0.30832 to 0.5653. This intervention ranked first or tied for first in 4 of 5 paired observations.

**Metric** · NDCG@3 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | First 12 dimensions at float32 storage precision | 0.30832204 | — |
| A | Four-bit prefix | 0.490676183 | +0.182354143 |
| B | **Sign code** · Winner | 0.565300733 | **+0.256978693** |

**Limits** · This simulates payload constraints, not packing or latency. Cached decimal inputs and float64 arithmetic are used for scores.

## Interventions

### A. Four-bit prefix

Use the first 96 coordinates, round after multiplying by 40, clip to signed four-bit integers and normalize the decoded slice.

### B. Sign code

Keep the sign of every embedding component and score against the full query vector.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Learn a separate scale per row or use the entire embedding.
- **B** · Rotate the features first or binarize the query too.

</details>

## Paired observations

Real ModelGrove fixtures in modelgrove/assets. 100 issue titles and authored probes from colbert, onerec, pygaggle, rqvae, splade, in order. Each required playbook earns binary gain. Within-repository experiments keep only positive scores. Pooling ranks all eligible documents. Ties use repository order then ID. TF-IDF uses scikit-learn defaults unless specified, fitted to the documents only. MiniLM uses cached vectors.

| Repository | Baseline | A | B |
|---|---:|---:|---:|
| colbert | 0.249461541 | 0.509600407 | 0.503918894 |
| onerec | 0.363561107 | 0.451923592 | 0.526567541 |
| pygaggle | 0.40855245 | 0.535315679 | 0.676014071 |
| rqvae | 0.329276225 | 0.513935163 | 0.56614936 |
| splade | 0.190758879 | 0.442606071 | 0.553853798 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/ranking.py#L541-L568) · `ranking.py` · `bits` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L11)
- [Case prompt](../../../oss/data/cases.jsonl#L11) · [Answer key](../../../oss/data/answers.jsonl#L11)

---

[← oss-q010](oss-q010.md) · [All cases](../../README.md) · [oss-q012 →](oss-q012.md)

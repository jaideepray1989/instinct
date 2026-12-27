# Which training negatives help a reranker find relevant legal provisions?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Search and reranking](README.md) · Original archive · `q15-legal-reranker-negatives`

## Problem

In a Chinese legal retrieval system the first-stage embedding retriever already finds nearly all relevant provisions within a large candidate pool, so you turn to the 0.6B cross-encoder reranker. Off the shelf it scores NDCG 0.517 and MRR 0.664 on a legal benchmark. You have labelled positives for fine-tuning. The candidate pool is large, and you decide where the training negatives come from.

**Objective** · Choose how to build training negatives so that NDCG rises the most.

### Constraints

- Fine-tune the 0.6B reranker only.
- Same positives and candidate budget for every option.

## Measured results

Fine-tuning with a fixed set of highly ranked but irrelevant documents from the first retriever raised CSAID NDCG by 0.0435 over the off-the-shelf reranker.

- **Metric** · NDCG on the CSAID benchmark
- **Comparison** · Head-to-head comparison
- **Effect** · NDCG over the off-the-shelf reranker

| ID | Intervention | Effect |
|---|---|---:|
| A | **Fixed hard negatives from the embedding retriever** · Winner | **+0.0435** |
| B | Online mining inside training | -0.0092 |
| C | Fixed hard negatives from the reranker itself | +0.0375 |
| D | Refresh negatives every epoch | +0.0279 |

**Limits** · One run per strategy; sampling settings also differ between strategies. On the source's other two datasets the order differs, so the answer is specific to this benchmark.

## Interventions

### A. Fixed hard negatives from the embedding retriever

Mine hard negatives once from the first-stage embedding retriever's top-ranked non-relevant documents.

### B. Online mining inside training

Select the hardest negatives on the fly at each step with the evolving model.

### C. Fixed hard negatives from the reranker itself

Mine hard negatives once, using the (frozen or initial) reranker's own highest-scoring non-relevant documents.

### D. Refresh negatives every epoch

Re-mine hard negatives with the current model between epochs.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Refreshing the negatives during training.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `Embedding-mined 0.8013 0.5603`
- `Self-Mined 0.7941 0.5543`
- `Epoch-dynamic 0.7781 0.5447`
- `Online-dynamic 0.8016 0.5076`

</details>

## Sources

- [Beyond Recall Saturation: Scaling Hard-Negative Reranker Training for Industrial Legal Retrieval](https://arxiv.org/abs/2610.24478) · 2026-10
  - Table III, CSAID rows
- [Case prompt](../../../archive/original/data/cases.jsonl#L15) · [Answer key](../../../archive/original/data/answers.jsonl#L15)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q14-pointwise-reranker-objective](q14-pointwise-reranker-objective.md) · [All cases](../../README.md) · [q28-resume-vacancy-matching →](q28-resume-vacancy-matching.md)

# What would improve top-ten hits in learned sparse product search?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Search and reranking](README.md) · Original archive · `q09-learned-sparse-product-search`

## Problem

You are building a learned sparse retriever for product search on a 1.5B-parameter LLM backbone. Every query and product becomes a weighted bag of vocabulary terms in an inverted index. Training uses a contrastive ranking loss plus a FLOPS-style sparsity regulariser, and only the query vector is L2-normalised. On a benchmark with 1M products, Hit@10 is 36%: BM25 gets 37 to 41% and a good dense model gets 54%. Representations stay dense for a long part of training before the regulariser thins them out, and the model tends to expand into terms that are not in the text.

**Objective** · Raise Hit@10.

### Constraints

- The output must stay a sparse term vector for an inverted index.
- Same training pairs.

## Measured results

Removing the training cap that kept only the strongest query and product terms cut Hit@10 from 50.7% to 36.2%, a loss of 14.5 percentage points.

- **Metric** · Hit@10 (%)
- **Comparison** · Leave-one-out ablation
- **Effect** · Hit@10 points, relative to the variant without the change

| ID | Intervention | Effect |
|---|---|---:|
| A | Repeat the input so every token sees full context | 0 |
| B | Bidirectional attention in the backbone | +0.7 |
| C | Residual boost for literal terms | Improved, size unavailable |
| D | Max pooling over tokens | -1.2 |
| E | **Hard cap on active terms during training** · Winner | **+14.5** |

**Limits** · Backbone variants are measured on the final model, the term cap by removing it.

## Interventions

### A. Repeat the input so every token sees full context

Echo embeddings: feed the text twice and embed the second copy.

### B. Bidirectional attention in the backbone

Remove the causal mask or otherwise make the LLM encoder bidirectional.

### C. Residual boost for literal terms

Explicitly compensate or up-weight the terms that literally occur in the query or product.

Improves all metrics; the source shows it only in a figure.

### D. Max pooling over tokens

SPLADE-style max pooling over token positions instead of last-token pooling.

### E. Hard cap on active terms during training

Keep only the top-k weighted terms per query and product during training (top-k pooling or a term window), so the loss focuses on the strongest terms from the start.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **E** · Only raising the weight of the soft sparsity regulariser.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `13.3 36.2 65.6 87.2`
- `25.3 50.7 78.1 93.9`
- `PROSPERbid-attention 22.3 51.4 78.7 93.6`
- `PROSPERmax-pooling 22.6 49.5 78.3 93.6`

</details>

## Sources

- [PROSPER: LLMs as Sparse Retrievers for First-Stage Product Search](https://arxiv.org/abs/2611.28645) · 2026-11-21
  - Tables 3 and 4, Figure 2
- [Case prompt](../../../archive/original/data/cases.jsonl#L9) · [Answer key](../../../archive/original/data/answers.jsonl#L9)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q04-reranker-distillation](q04-reranker-distillation.md) · [All cases](../../README.md) · [q14-pointwise-reranker-objective →](q14-pointwise-reranker-objective.md)

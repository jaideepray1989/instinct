# How can a visual feed predict the next item with one token per past interaction?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Generative retrieval and recommendation (GR)](README.md) · Original archive · `q10-discovery-generative-retrieval`

## Problem

A generative retrieval model for a visual discovery feed predicts the next item's five-token semantic id from a long engagement history. The ids come from quantising a multimodal content embedding. To keep long histories cheap, later positions can read each past item only through one dense token, and that token is a projection of two pretrained embeddings: the content embedding and an engagement-graph embedding. The type of action the user took is logged for every event. With 6,144 context tokens and a beam of 100, Recall@100 is about 2.9%.

**Objective** · Raise Recall@100.

### Constraints

- No extra input tokens per history item.
- Same beam width.

## Measured results

Removing semantic ID embeddings from past items’ history tokens cut Recall@100 from 4.00% to 2.92%, a 27% relative drop.

- **Metric** · Recall@100 (%)
- **Comparison** · Leave-one-out ablation
- **Effect** · percent of Recall@100 lost when the component is removed from the full model

| ID | Intervention | Effect |
|---|---|---:|
| A | Add an engagement-graph embedding to the item token | +1.2 |
| B | Condition generation on the desired outcome | +17 |
| C | **Fold the item's semantic-id embeddings into its history token** · Winner | **+27** |
| D | Add a multimodal content embedding to the item token | 0 |

**Limits** · Recall@100 is 4.00 for the full model.

## Interventions

### A. Add an engagement-graph embedding to the item token

Include a collaborative or graph embedding learned from engagement in the item representation.

### B. Condition generation on the desired outcome

Condition the decoder on the target action or goal (e.g. save, click, long view).

### C. Fold the item's semantic-id embeddings into its history token

Feed the discrete semantic-id (codebook token) embeddings of each past item into its dense representation, by a small attention layer, sum or concatenation.

### D. Add a multimodal content embedding to the item token

Include a pretrained content or image-text embedding in the item representation.

No measurable change: recall moves by about 1% when it is removed.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **C** · Adding the id tokens as extra positions.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `– SID fusion 0.98 −36.6% 2.92 −27.0%`
- `– goal conditioning 1.38 −10.7% 3.32 −17.0%`

</details>

## Sources

- [PinGER: Token-Efficient Generative Retrieval with Semantic IDs](https://arxiv.org/abs/2610.33435) · 2026-10-24
  - Table 8
- [Case prompt](../../../archive/original/data/cases.jsonl#L10) · [Answer key](../../../archive/original/data/answers.jsonl#L10)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q03-generative-retrieval-tail](q03-generative-retrieval-tail.md) · [All cases](../../README.md) · [q13-ecommerce-generative-search →](q13-ecommerce-generative-search.md)

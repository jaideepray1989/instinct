# How can a toy store recommend products for several interests in one pass?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Generative retrieval and recommendation (GR)](README.md) · Original archive · `q34-one-pass-genrec-interests`

## Problem

A generative recommender built on a 0.6B language model reads the titles of a user's past items and predicts the next item's semantic id in a single pass. Each item has a four-part id from residual quantisation, one prediction vector serves all four parts, and training is plain cross-entropy on the id. On a toys catalogue NDCG@10 is about 0.05. Users often have several interests at once, and the exact code combination of a rare item is almost never seen in training.

**Objective** · Raise NDCG@10.

### Constraints

- One forward pass, no autoregressive beam search.
- Same backbone.

## Measured results

Replacing 32 parallel item codes in the full model with four residual codes cost 1.54 points on the 100-point NDCG@10 scale for toys.

- **Metric** · NDCG@10 (x100)
- **Comparison** · Leave-one-out ablation
- **Effect** · points lost when the component is replaced in the full system

| ID | Intervention | Effect |
|---|---|---:|
| A | **Longer ids made of parallel codes** · Winner | **+1.54** |
| B | Several interest slots with a mixture loss | +0.87 |
| C | Tie the ids to item text | +0.71 |

**Limits** · One dataset and one seed for the id comparison. Interest slots trained with a plain average loss gain almost nothing (5.703 against 5.664).

## Interventions

### A. Longer ids made of parallel codes

Give each item many sub-codes (for example 32) from product quantisation or hashing that do not depend on each other, instead of a few residual codes.

### B. Several interest slots with a mixture loss

Predict with several learned interest tokens or heads per user, score items under each and train with a mixture or winner-takes-most loss.

### C. Tie the ids to item text

Auxiliary training objectives that link semantic ids and titles or other text, in either direction.


## Sources

- [LAMP: Language-Aligned Multi-Intent Parallel Decoding of Semantic IDs for Generative Recommendation](https://arxiv.org/abs/2611.41409) · 2026-11-30
  - Table 2, Toys
- [Case prompt](../../../archive/original/data/cases.jsonl#L34) · [Answer key](../../../archive/original/data/answers.jsonl#L34)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. Source locators replace the original excerpts. The cited studies retain their own terms.

---

[← q33-store-search-generator](q33-store-search-generator.md) · [All cases](../../README.md) · [oss-q003 →](oss-q003.md)

# Where should a two-tower feed retriever get more informative negatives?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Recommender systems](README.md) · Original archive · `q32-two-tower-easy-negatives`

## Problem

A two-tower retriever for a content feed learns from billions of interactions, and the other items in the batch serve as negatives. Most of them have nothing to do with the positive item, so the model tells them apart easily and learns little from them. On public datasets the same setup reaches an HR@50 of 0.225 on films and 0.008 on electronics. Item titles and descriptions are available.

**Objective** · Raise HR@50 by changing where the negatives come from.

### Constraints

- The two-tower architecture stays.
- Training throughput must not drop noticeably.

## Measured results

Drawing extra negatives from the positive item’s semantic cluster raised HR@50 by 32.2% on average across four datasets relative to using only other items in the batch.

- **Metric** · HR@50
- **Comparison** · Head-to-head comparison
- **Effect** · % over in-batch negatives, mean of four public datasets

| ID | Intervention | Effect |
|---|---|---:|
| A | **Negatives from the positive item's own semantic cluster** · Winner | **+32.2** |
| B | Uniform negatives from a global item pool | +19.9 |
| C | Memory of earlier batches | +12.5 |
| D | Highest-scoring items of a random sample | +5 |
| E | Nearest-neighbour hard negatives from the whole corpus | +19.4 |

**Limits** · Means computed by the benchmark authors. The winner leads on each dataset. Read from version 2 (6 July 2026).

## Interventions

### A. Negatives from the positive item's own semantic cluster

Group items by meaning (for example with a language model or content embeddings) and draw extra negatives from the same cluster as the positive, out of a global item pool.

### B. Uniform negatives from a global item pool

Add random negatives from outside the batch, drawn from a maintained pool of all items.

### C. Memory of earlier batches

Cross-batch memory: reuse item embeddings of previous batches as extra negatives.

### D. Highest-scoring items of a random sample

Dynamic negative sampling: draw random items and keep those the current model scores highest.

### E. Nearest-neighbour hard negatives from the whole corpus

ANCE-style: use a periodically rebuilt nearest-neighbour index to pick each query's closest non-positive items.


## Sources

- [Real-Time Hard Negative Sampling via LLM-based Clustering for Large-Scale Two-Tower Retrieval](https://arxiv.org/abs/2607.00448) · 2026-07
  - Table 1, HR@50
- [Case prompt](../../../archive/original/data/cases.jsonl#L32) · [Answer key](../../../archive/original/data/answers.jsonl#L32)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. Source locators replace the original excerpts. The cited studies retain their own terms.

---

[← q31-million-item-negatives](q31-million-item-negatives.md) · [All cases](../../README.md) · [oss-q014 →](oss-q014.md)

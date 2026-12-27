# How should a recommender train to predict 48 parts of an item code at once?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Generative retrieval and recommendation (GR)](README.md) · Original archive · `q27-one-pass-codes-hard-labels`

## Problem

A generative recommender predicts an item's 48-part semantic code in one parallel pass, and every part is trained against the one-hot code of the item the user took next. On a beauty catalogue Recall@10 is 0.094. The target says nothing about other items the same user might just as well have taken. A standard sequential model over item ids (SASRec), trained on the same data, is at hand; on its own it reaches only 0.061.

**Objective** · Raise Recall@10.

### Constraints

- Same semantic codes and backbone.
- Same interaction data.

## Measured results

Learning from the ID model’s full probability distribution over items raised Recall@10 by 0.0154 over training on one-hot targets, from 0.0940 to 0.1094.

- **Metric** · Recall@10
- **Comparison** · Head-to-head comparison
- **Effect** · Recall@10 over training on one-hot targets

| ID | Intervention | Effect |
|---|---|---:|
| A | Use only the id-based model's top item | +0.0101 |
| B | Generate the code step by step | -0.0236 |
| C | **Soft targets from the id-based model's full distribution** · Winner | **+0.0154** |

**Limits** · Distilling at code level gives +0.0129. The step-by-step effect uses the better of two published autoregressive baselines. The order is the same on the source's other two datasets.

## Interventions

### A. Use only the id-based model's top item

Add that model's highest-scoring item or code as an extra target, hard or uniformly smoothed.

### B. Generate the code step by step

Predict the code parts autoregressively with beam search instead of in parallel.

### C. Soft targets from the id-based model's full distribution

Distil the id-based model's probability distribution over items into the code predictions, at item level or as per-position code probabilities.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **C** · Using only its top item.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `AsymRec 0.0645 0.0940 0.0452 0.0547`
- `IDM (full) 0.1094 0.0590`
- `CMM (full) 0.1069 0.0592`
- `Top-1 item 0.1041 0.0548`
- `Uniform-smoothed item 0.1038 0.0548`
- `HSTU 0.0469 0.0704 0.0314 0.0389`

</details>

## Sources

- [Knowledge Distillation across Item and Code Spaces for Parallel Generative Recommendation](https://arxiv.org/abs/2610.32943) · 2026-10-23
  - Tables 2 and 3, Beauty
- [Case prompt](../../../archive/original/data/cases.jsonl#L27) · [Answer key](../../../archive/original/data/answers.jsonl#L27)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q20-personalised-search-generation](q20-personalised-search-generation.md) · [All cases](../../README.md) · [q33-store-search-generator →](q33-store-search-generator.md)

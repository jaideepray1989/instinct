# How can product content improve click prediction in shopping search?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Ads and click prediction](README.md) · Original archive · `q22-ctr-content-features`

## Problem

The click model of a very large shopping search engine ranks products with conventional id features: user, item, query and context ids plus past behaviour. Items with little traffic have uninformative ids, and their AUC is poor. Product images, titles and query text are not used at all, although strong pretrained multimodal encoders are available. Differences between good models are measured in hundredths of an AUC point.

**Objective** · Raise offline AUC by bringing in content or relevance information.

### Constraints

- The ranker keeps its architecture and stays trained on clicks.
- No heavy encoder at request time.

## Measured results

The best model using discrete content codes beat the ID-only click ranker by 0.25 AUC percentage points. It also used query-guided attention and pretraining on query–product relevance.

- **Metric** · AUC (percentage points)
- **Comparison** · Head-to-head comparison
- **Effect** · AUC points over the id-only ranker

| ID | Intervention | Effect |
|---|---|---:|
| A | **Turn content into discrete ids the ranker learns embeddings for** · Winner | **+0.25** |
| B | Learn relevance together with clicks | +0.1 |
| C | Feed continuous content embeddings | +0.05 |

**Limits** · Method-level comparison. The best variant also pretrains on query-item relevance, which accounts for about 0.05 of its gain.

## Interventions

### A. Turn content into discrete ids the ranker learns embeddings for

Quantise image or text content into discrete codes (semantic ids, visual ids, residual-quantised tokens) and learn their embeddings inside the click model.

Best variant: fine-grained multi-scale codes read by query-conditioned attention, +0.25. Three other id variants gave +0.12 to +0.16.

### B. Learn relevance together with clicks

Add query-item relevance as a joint task, or couple a relevance model with the click model.

+0.10 for coupling a relevance model, +0.04 for plain joint training.

### C. Feed continuous content embeddings

Add pretrained image, text or LLM embeddings as dense input features, frozen or projected.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Feeding the continuous content vector itself.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `LEARN-style embedding (Jia et al., 2025) +0.05 +0.04 +0.14 +0.09 +0.18`
- `RQ-VAE SID (Singh et al., 2024) +0.12`
- `COINS (Zhao et al., 2026) +0.16`
- `PRECTR (Chen et al., 2025) +0.10`
- `Joint relevance + CTR (Chen et al., 2026) +0.04`
- `FineSID (Ours) +0.25 +0.26 +0.38 +0.34 +0.75`

</details>

## Sources

- [Progressive Learning from Content to Relevance to Personalization for CTR Prediction](https://arxiv.org/abs/2610.29138) · 2026-10-21
  - Table 2
- [Case prompt](../../../archive/original/data/cases.jsonl#L22) · [Answer key](../../../archive/original/data/answers.jsonl#L22)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q16-noisy-conversion-labels](q16-noisy-conversion-labels.md) · [All cases](../../README.md) · [q24-ctr-history-depth →](q24-ctr-history-depth.md)

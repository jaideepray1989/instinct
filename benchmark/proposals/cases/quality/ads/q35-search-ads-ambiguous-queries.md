# How can search ads cover several meanings of a short query?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Ads and click prediction](README.md) · Original archive · `q35-search-ads-ambiguous-queries`

## Problem

A shop's search-advertising system replaces its separate retrieval and ranking stages by one model. A language model reads the query and the user context and produces one continuous vector; products are fetched by similarity to it, and a shared MLP scores them. Short queries can mean several valid things. Recall@100 is 65.7%. Logs show which products were shown and which were clicked. A larger model that reasons step by step can be used offline.

**Objective** · Raise Recall@100.

### Constraints

- No step-by-step reasoning at serving time.
- Candidates are fetched by vector search.

## Measured results

Replacing four query intent vectors with one cut Recall@100 by 8.91 percentage points, from 74.57% to 65.66%. The comparison also changed how many clicked products supplied training labels.

- **Metric** · Recall@100 (%)
- **Comparison** · Leave-one-out ablation
- **Effect** · Recall@100 points lost when the component is removed from the full model

| ID | Intervention | Effect |
|---|---|---:|
| A | Train against products that were shown but not clicked | +1.82 |
| B | Condition the ranker on the intent that found the product | +1.01 |
| C | **Several intent vectors per query** · Winner | **+8.91** |
| D | Learn from written rationales | +0.48 |

**Limits** · Going from one to four vectors also changes how many clicked products per query are used in training, so the effect mixes search breadth and supervision.

## Interventions

### A. Train against products that were shown but not clicked

Add a ranking or contrastive loss that scores clicked products above exposed non-clicked and in-batch negatives.

### B. Condition the ranker on the intent that found the product

Replace the shared MLP by a ranker (for example mixture of experts) that receives the matching intent vector.

### C. Several intent vectors per query

Produce multiple complementary vectors for one query, search with each and merge the results.

### D. Learn from written rationales

Supervise or distil the model with step-by-step reasoning written by a larger model.

<details>
<summary>Evidence excerpts from the archive</summary>

- `GRAM-RR 0.6373 0.7457 0.6456 0.0086`
- `w/o PID 0.5457 0.6566 0.6482 0.0142`
- `w/o RPA 0.6031 0.7275 0.6368 0.0093`
- `w/o ICR 0.6162 0.7356 0.6230 0.0125`
- `w/o CoT Supervision 0.6132 0.7409 0.6387 0.0085`

</details>

## Sources

- [GRAM-RR: Generative Rationale Alignment for Multi-Intent Retrieval and Ranking in E-commerce Search](https://arxiv.org/abs/2612.12974) · 2026-12-08
  - Table 3
- [Case prompt](../../../archive/original/data/cases.jsonl#L35) · [Answer key](../../../archive/original/data/answers.jsonl#L35)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q24-ctr-history-depth](q24-ctr-history-depth.md) · [All cases](../../README.md) · [q36-ads-compressed-history →](q36-ads-compressed-history.md)

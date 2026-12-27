# How can a passage reranker improve ordering while keeping a useful score cutoff?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Search and reranking](README.md) · Original archive · `q14-pointwise-reranker-objective`

## Problem

You train a 0.8B reranker that answers yes or no for each query-passage pair and ranks by P(yes). It is trained with binary cross-entropy on hard relevance labels; graded relevance scores from a stronger judge are also available. Its nDCG@10 on BEIR and MTEB reranking trails rerankers trained on lists by more than a point. The downstream system drops passages below a fixed score cutoff, and today that cutoff is stable from one retraining to the next.

**Objective** · Raise nDCG@10 while keeping a usable absolute score.

### Constraints

- Same model size and training data.

## Measured results

Combining binary cross-entropy with losses that compare passages for the same query improved BEIR nDCG@10 by 1.33 points over binary cross-entropy on hard labels alone.

- **Metric** · BEIR nDCG@10
- **Comparison** · Head-to-head comparison
- **Effect** · nDCG@10 points over hard-label binary cross-entropy

| ID | Intervention | Effect |
|---|---|---:|
| A | **Combine cross-entropy with within-query ranking losses** · Winner | **+1.33** |
| B | Replace cross-entropy with ranking losses only | +1.01 |
| C | Soft teacher targets for cross-entropy | -0.03 |

**Limits** · The source reports every objective relative to the mixed one; signs are flipped here to use hard-label cross-entropy as the baseline.

## Interventions

### A. Combine cross-entropy with within-query ranking losses

Keep the pointwise loss and add pairwise and/or listwise terms computed within a query's candidates.

### B. Replace cross-entropy with ranking losses only

Train only with pairwise, listwise or contrastive losses.

Score level drifts between retrains.

### C. Soft teacher targets for cross-entropy

Keep pointwise cross-entropy but train on graded or soft relevance targets.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Replacing the pointwise loss entirely.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `BCE, hard targets -1.33`
- `BCE, soft targets -1.36`
- `Shape terms only -0.32`

</details>

## Sources

- [Instinct-Reranker: From Ranking to Decisions in Retrieval](https://arxiv.org/abs/2612.00868) · 2026-12-01
  - Table 14
- [Case prompt](../../../archive/original/data/cases.jsonl#L14) · [Answer key](../../../archive/original/data/answers.jsonl#L14)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q09-learned-sparse-product-search](q09-learned-sparse-product-search.md) · [All cases](../../README.md) · [q15-legal-reranker-negatives →](q15-legal-reranker-negatives.md)

# Which shopper actions should a sponsored search ranker use to predict orders?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Ads and click prediction](README.md) · Original archive · `q02-sponsored-search-history`

## Problem

A sponsored-product ranker in e-commerce search predicts clicks and 7-day orders. It is a transformer over the shopper's 100 most recent actions, and the candidate product is fused into every action token before attention. Each shopper has on the order of a thousand actions in the past year, but the auction's latency budget allows encoding only about 200 of them. Product and query text embeddings exist. The search query and the candidate have no tokens of their own in the sequence, and training uses only the ranking heads' losses.

**Objective** · Raise offline 7-day-order AUC over the production model without hurting click AUC.

### Constraints

- At most about 200 encoded actions per request.
- Auction-time latency.

## Measured results

Without older actions matched to the query and product, the full ranker lost 2.80 percentage points of relative seven-day order AUC. Its result went from 2.19% above production to 0.61% below.

- **Metric** · order-7d AUC (% vs production)
- **Comparison** · Leave-one-out ablation
- **Effect** · percentage points of relative AUC lost when the component is removed from the full model

| ID | Intervention | Effect |
|---|---|---:|
| A | Auxiliary next-action loss | +0.73 |
| B | Dedicated query and candidate context tokens | +1.91 |
| C | Remove early candidate fusion | -8.25 |
| D | **Retrieve relevant actions from the long history** · Winner | **+2.8** |

**Limits** · Effects are differences between the full model M3 (+2.19) and M0, M4, M5, M6. Results are relative to production; the source did not keep uncertainty estimates.

## Interventions

### A. Auxiliary next-action loss

Add an auxiliary next-item or next-action prediction loss on the recent sequence.

### B. Dedicated query and candidate context tokens

Insert the query and/or the candidate as their own tokens in the sequence encoder so history can attend to them.

### C. Remove early candidate fusion

Drop the token-level candidate fusion, for example to cache the user sequence independently of the candidate (late fusion or two-tower).

### D. Retrieve relevant actions from the long history

Select older actions from the long-term (e.g. one-year) history by similarity to the candidate product and/or the search query, and add them to the recent window.

Candidate-only retrieval gave +1.35 and query-only +1.16 over production; both together +2.19.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **D** · Simply lengthening the recent window, or compressing history without relevance to the query or candidate.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `M0 +0.46 -0.61`
- `M3 +1.37 +2.19`
- `M4 +0.45 +0.28`
- `M5 +1.11 +1.46`
- `M6 -4.71 -6.06`

</details>

## Sources

- [Query- and Candidate-Aware Long User Sequence Modeling for Sponsored Product Ranking in Search](https://arxiv.org/abs/2611.11675) · 2026-11-08
  - Table 2
- [Case prompt](../../../archive/original/data/cases.jsonl#L2) · [Answer key](../../../archive/original/data/answers.jsonl#L2)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q01-ads-cvr-mixed-features](q01-ads-cvr-mixed-features.md) · [All cases](../../README.md) · [q05-ctr-saturated-architecture →](q05-ctr-saturated-architecture.md)

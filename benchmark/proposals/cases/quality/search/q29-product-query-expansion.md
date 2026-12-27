# How can generated product queries add useful terms without drifting off topic?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Search and reranking](README.md) · Original archive · `q29-product-query-expansion`

## Problem

To close the gap between shoppers' words and product text, a T5-base model writes likely search queries for every product, and they are appended to the product before lexical indexing. It was fine-tuned on product-query pairs. Among its top five queries per product, too many have nothing to do with the product, and others only repeat its title. A separate model that judges query-product relevance is available and cheap to run offline.

**Objective** · Cut the share of irrelevant generated queries without losing useful new words.

### Constraints

- T5-base stays the generator.
- Nothing changes at query time.

## Measured results

Training T5 on pairs of generated queries ranked by a relevance model reduced the share of irrelevant top-five queries by 49.87% relative to supervised fine-tuning alone.

- **Metric** · irrelevant share of the top five generated queries
- **Comparison** · Head-to-head comparison
- **Effect** · % relative reduction against the fine-tuned model

| ID | Intervention | Effect |
|---|---|---:|
| A | Filter the generated queries | +15.15 |
| B | A second round of preference tuning | +0.53 |
| C | **Preference-tune the generator with the relevance model** · Winner | **+49.87** |

**Limits** · Small evaluation set of 1,000 products. Filtering keeps slightly more new words per product (5.8 against 5.0). Tuning and filtering together cut irrelevant queries by 64.5%.

## Interventions

### A. Filter the generated queries

Drop generated queries whose predicted relevance is low before indexing.

### B. A second round of preference tuning

Repeat the preference-tuning step on the already tuned model.

### C. Preference-tune the generator with the relevance model

Score the generator's own outputs with the relevance model, build better/worse pairs and train with DPO or a similar preference or reward method.

<details>
<summary>Evidence excerpts from the archive</summary>

- `QGDPO T5-base SFT + DPO +8.07% -49.87% 5.0`
- `QGDPO2 T5-base SFT + DPO + DPO +7.78% -50.40% 5.2`
- `T5-base SFT +1.49% -15.15% 5.8`
- `T5-base SFT + DPO +9.63% -64.48% 4.9`

</details>

## Sources

- [Query Generation with Direct Preference Optimization for Document Expansion in E-commerce Search](https://arxiv.org/abs/2610.04352) · 2026-10-03
  - Table 1
- [Case prompt](../../../archive/original/data/cases.jsonl#L29) · [Answer key](../../../archive/original/data/answers.jsonl#L29)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q28-resume-vacancy-matching](q28-resume-vacancy-matching.md) · [All cases](../../README.md) · [oss-q007 →](oss-q007.md)

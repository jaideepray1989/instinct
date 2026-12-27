# What should a product search generator learn in one more supervised training stage?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Generative retrieval and recommendation (GR)](README.md) · Original archive · `q13-ecommerce-generative-search`

## Problem

In e-commerce search an LLM generates the semantic ids of products for a query. Its prompt has the current query and the ids of products the user interacted with. The last id token is a rank within its prefix that reflects business value. After supervised fine-tuning, HR@1 is 6.39%, HR@10 is 26.33% and HR@100 is 54.59%. You can run one more supervised stage before RL. For each training pair you also know the sales value, the query-item conversion strength, the user's recent search queries, and a cross-domain interest profile.

**Objective** · Raise HR@10 in this supervised stage.

### Constraints

- Same model and semantic ids.
- One additional SFT stage.

## Measured results

Adding recent searches and a summary of long-term interests to the prompt raised HR@10 by 0.26 percentage points over the supervised model.

- **Metric** · HR@10
- **Comparison** · Each change compared with its control
- **Effect** · percentage points of HR@10 over the SFT baseline

| ID | Intervention | Effect |
|---|---|---:|
| A | Ordinal supervision on the rank token | +0.13 |
| B | **Richer intent context in the prompt** · Winner | **+0.26** |
| C | Weight examples by value or conversion strength | +0.05 |
| D | Weight the loss by id level | 0 |

**Limits** · Read from version 2 (8 Nov 2026); first posted in September 2026. Value weighting helps value-weighted recall far more than plain HR.

## Interventions

### A. Ordinal supervision on the rank token

Treat neighbouring rank-token values as near misses instead of unrelated classes (ordinal or soft labels).

### B. Richer intent context in the prompt

Add the user's recent search queries and/or a summary of long-term interests to the model input.

### C. Weight examples by value or conversion strength

Re-weight training pairs by sales value, conversion or query-item strength.

### D. Weight the loss by id level

Put different loss weights on coarse and fine id tokens.

<details>
<summary>Evidence excerpts from the archive</summary>

- `Recent queries + global summary +0.10 +0.26`
- `LO-SFT +0.06 +0.13`
- `Level-weighted loss -0.02 0.00`

</details>

## Sources

- [VARG: Value-Aware and Ranking-Aligned Generative Retrieval for Dynamic E-commerce Search](https://arxiv.org/abs/2609.14493) · 2026-09
  - Table 1(a)
- [Case prompt](../../../archive/original/data/cases.jsonl#L13) · [Answer key](../../../archive/original/data/answers.jsonl#L13)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q10-discovery-generative-retrieval](q10-discovery-generative-retrieval.md) · [All cases](../../README.md) · [q18-rl-hurts-generative-search →](q18-rl-hurts-generative-search.md)

# How can reinforcement learning recover lost accuracy in generative product search?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Generative retrieval and recommendation (GR)](README.md) · Original archive · `q18-rl-hurts-generative-search`

## Problem

An industrial generative-search model (GPT-2-small size) maps a query to a three-token semantic id. After supervised fine-tuning, HR@6 on order queries is 0.4103. You then add GRPO, rewarding generated ids that match items the user engaged with, to push higher-value items up. HR@6 drops to 0.3910. A sampled id earns reward only when it matches a positive item exactly, so most samples earn nothing. A query usually has several positive items in the logs.

**Objective** · Change the RL stage so that it beats the supervised model.

### Constraints

- Same model, ids and logs.

## Measured results

Keeping a supervised loss on all known positive items during GRPO raised order-query HR@6 by 0.0250 over GRPO alone, from 0.3910 to 0.4160.

- **Metric** · HR@6 on order queries
- **Comparison** · Each change compared with its control
- **Effect** · HR@6 over vanilla GRPO

| ID | Intervention | Effect |
|---|---|---:|
| A | **Keep a supervised multi-positive loss during RL** · Winner | **+0.025** |
| B | Reward coarse prefixes first, then full ids | +0.0157 |

**Limits** · Both together reach 0.4217, 2.78% above the supervised model.

## Interventions

### A. Keep a supervised multi-positive loss during RL

Optimise the RL objective jointly with a supervised loss on the query's known positive items.

### B. Reward coarse prefixes first, then full ids

Curriculum or shaped reward that gives credit for matching id prefixes and extends to the full id.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Only adding a KL penalty to the SFT model.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `w/o DHCL 0.2764 0.1830 0.4160`
- `w/o MSFT 0.2692 0.1741 0.4067`
- `w/o both 0.2588 0.1691 0.3910`

</details>

## Sources

- [WeGR: Towards Unified Generative Retrieval via Behavior-aware Tokenization and Preference Alignment](https://arxiv.org/abs/2610.16979) · 2026-10
  - Table 3, reinforcement learning rows
- [Case prompt](../../../archive/original/data/cases.jsonl#L18) · [Answer key](../../../archive/original/data/answers.jsonl#L18)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q13-ecommerce-generative-search](q13-ecommerce-generative-search.md) · [All cases](../../README.md) · [q20-personalised-search-generation →](q20-personalised-search-generation.md)

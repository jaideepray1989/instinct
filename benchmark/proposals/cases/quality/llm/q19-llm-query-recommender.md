# How can a film recommender train a query writer without human search queries?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Large language models (LLM)](README.md) · Original archive · `q19-llm-query-recommender`

## Problem

You recommend films and series by letting a 7B language model read a user's history and write a search query, which a fixed dense retriever runs against the catalogue. Interaction logs contain no queries, so the supervision has to be created: any LLM can write a plausible query for the item a user chose next. Untrained, the query writer reaches a Recall@10 of 5.5%. The plan is supervised fine-tuning, then reinforcement learning. The retriever can be called as often as needed during training.

**Objective** · Raise Recall@10 of the final recommendations.

### Constraints

- The retriever and the item index stay fixed.
- No human-written queries.

## Measured results

Skipping the check that generated training queries actually retrieved the chosen item cut Recall@10 from 8.00% to 6.36%, a loss of 1.64 percentage points.

- **Metric** · Recall@10 (%)
- **Comparison** · Leave-one-out ablation
- **Effect** · Recall@10 points lost when the component is removed from the full method

| ID | Intervention | Effect |
|---|---|---:|
| A | Several queries per user | +0.55 |
| B | **Fine-tune only on queries the retriever confirms** · Winner | **+1.64** |
| C | Reinforcement learning on the retrieval result | +0.94 |
| D | Penalise drift from the fine-tuned model during RL | +0.57 |

**Limits** · The RL effect is the full method against supervised fine-tuning alone (8.00 and 7.06). Removing the retriever check also lowers recall on the source's other two datasets, by less.

## Interventions

### A. Several queries per user

Generate multiple different queries per user and fuse their result lists.

### B. Fine-tune only on queries the retriever confirms

Run each generated training query through the retriever and keep, choose or rank only queries that actually return the user's item before using them as fine-tuning targets.

### C. Reinforcement learning on the retrieval result

Optimise the query writer with RL or preference tuning, rewarded by whether or where the observed item appears in the retrieved list.

### D. Penalise drift from the fine-tuned model during RL

Add a KL or similar penalty that keeps the RL policy close to the supervised model.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **B** · Fine-tuning on generated queries without checking what they retrieve, or using the retrieval result only as an RL reward.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `Full 6.50 8.00 10.25 13.67 4.59 5.07 5.64 6.32`
- `w/o verification 4.76 6.36 7.98 11.13 3.52 4.03 4.44 5.07`
- `SFT only 5.08 7.06 8.92 11.44 3.69 4.33 4.80 5.30`
- `w/o multi-query 5.93 7.45 9.17 11.63 4.26 4.75 5.19 5.68`

</details>

## Sources

- [R2QRec: Learning Recommendation Queries from Retrieval Feedback](https://arxiv.org/abs/2610.39984) · 2026-10-29
  - Table 3
- [Case prompt](../../../archive/original/data/cases.jsonl#L19) · [Answer key](../../../archive/original/data/answers.jsonl#L19)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q12-text-to-sql-agent](q12-text-to-sql-agent.md) · [All cases](../../README.md) · [q26-llm-ranker-item-vectors →](q26-llm-ranker-item-vectors.md)

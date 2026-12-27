# What helps a text-to-SQL agent return the correct result set?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Large language models (LLM)](README.md) · Original archive · `q12-text-to-sql-agent`

## Problem

You train a 14B code model with reinforcement learning as a multi-turn text-to-SQL agent. It drafts exploratory SQL, sees the execution result, revises, and submits a final query. The reward is +1 when the final result set matches and 0 otherwise. The prompt contains the database's complete schema. Execution accuracy on BIRD dev is 66.4%. A 7B helper model and a small embedding model are available.

**Objective** · Raise execution accuracy on BIRD dev.

### Constraints

- Same base model.
- No extra training databases.

## Measured results

Skipping the step that selected relevant tables, columns and values before SQL generation cut execution accuracy on BIRD dev from 74.95% to 66.42%, a loss of 8.53 percentage points.

- **Metric** · BIRD-dev execution accuracy (%)
- **Comparison** · Leave-one-out ablation
- **Effect** · accuracy points lost when the component is removed from the full system

| ID | Intervention | Effect |
|---|---|---:|
| A | Stabilise the dense credit signal | +1.81 |
| B | **Schema linking before generation** · Winner | **+8.53** |
| C | Step-level credit from execution feedback | +3.01 |

**Limits** · Read from version 4 (8 Oct 2026); first posted in August 2026.

## Interventions

### A. Stabilise the dense credit signal

Clip, mask, decay or sign-weight a token-level distillation or credit signal so it does not spread to irrelevant tokens.

Best of four variants: clipping 1.81, action masking 1.52, decay 1.34, sign-aware weights 1.03.

### B. Schema linking before generation

First select the tables, columns and values relevant to the question, then generate SQL against that reduced schema.

### C. Step-level credit from execution feedback

Turn execution results into dense supervision: a teacher or self-distillation signal that sees the feedback in hindsight, or per-step/process rewards.

<details>
<summary>Evidence excerpts from the archive</summary>

- `w/o Schema Grounding 66.42`
- `w/o Execution Hindsight 71.94`
- `SERL-SQL (Full) 74.95`

</details>

## Sources

- [SERL-SQL: Selective Hindsight Distillation for Text-to-SQL Reinforcement Agentic Learning](https://arxiv.org/abs/2608.00485) · 2026-08
  - Table 2
- [Case prompt](../../../archive/original/data/cases.jsonl#L12) · [Answer key](../../../archive/original/data/answers.jsonl#L12)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q06-continued-pretraining-flat](q06-continued-pretraining-flat.md) · [All cases](../../README.md) · [q19-llm-query-recommender →](q19-llm-query-recommender.md)

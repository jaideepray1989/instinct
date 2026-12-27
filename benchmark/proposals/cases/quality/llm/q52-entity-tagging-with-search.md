# How can a language model use web search to tag unfamiliar named entities?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Large language models (LLM)](README.md) · Original archive · `q52-entity-tagging-with-search`

## Problem

A language model tags named entities and may call a search engine for names it does not know. Prompted without training it averages a micro-F1 of 48 over four datasets. Training it directly with reinforcement learning, rewarded for correct entities, gives 70.5: it never learns to write useful search queries or to use the results well. Labelled sentences are available.

**Objective** · Raise the average micro-F1.

### Constraints

- Same base model.
- Searching stays the model's own decision.

## Measured results

Removing supervised practice in tagging, searching and merging results before reinforcement learning cut mean micro-F1 by 17.03 points, from 87.52 to 70.49 across four datasets.

- **Metric** · micro-F1, mean of four datasets
- **Comparison** · Leave-one-out ablation
- **Effect** · F1 points lost when the component is removed from the full method

| ID | Intervention | Effect |
|---|---|---:|
| A | Reinforcement learning on the whole task | +3.95 |
| B | Reward the benefit of a search | +2.91 |
| C | **Supervised training on the sub-tasks before RL** · Winner | **+17.03** |
| D | Reason before answering | +1.36 |

**Limits** · Leaving the search and merging tasks out of the supervised stage costs 6.8 of the 17 points.

## Interventions

### A. Reinforcement learning on the whole task

Optimise the full tag-and-search behaviour with RL.

### B. Reward the benefit of a search

Add a reward term for whether searching helped, or a cost for needless searches.

### C. Supervised training on the sub-tasks before RL

First fine-tune the model on supervised examples of its sub-tasks: tagging from the text, deciding when to search and writing the query, and merging search results into the answer.

### D. Reason before answering

Let the model write out its reasoning before the final answer.

<details>
<summary>Evidence excerpts from the archive</summary>

- `Base model 51.50 56.53 44.24 39.96 48.06`
- `w/o RL 87.94 83.46 85.12 77.77 83.57`
- `w/o MTCI 71.92 67.84 74.63 67.58 70.49`
- `w/o CoT 89.84 84.73 89.37 80.71 86.16`
- `88.71 83.68 86.64 79.39 84.61`
- `NE-R1 (full) 91.05 85.44 91.89 81.70 87.52`

</details>

## Sources

- [NE-R1: Enhancing Named Entity Recognition Model via Reinforcement Learning](https://arxiv.org/abs/2609.02366) · 2026-09-02
  - Table 3
- [Case prompt](../../../archive/original/data/cases.jsonl#L52) · [Answer key](../../../archive/original/data/answers.jsonl#L52)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q46-essay-scores-few-labels](q46-essay-scores-few-labels.md) · [All cases](../../README.md) · [q11-behaviour-sequence-encoder →](../recsys/q11-behaviour-sequence-encoder.md)

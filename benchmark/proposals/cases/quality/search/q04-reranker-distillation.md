# How should an 8B reranker learn from a larger teacher and still score in one pass?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Search and reranking](README.md) · Original archive · `q04-reranker-distillation`

## Problem

You serve an 8B reranker that orders a window of documents in one forward pass: the logits of the document-id tokens at the first output position are used as scores. It is distilled from a 27B generative reranker. The teacher ranked the training windows once, offline, and the student is trained with a RankNet loss on those rankings. nDCG@10 is 63.4 on TREC DL, 57.4 on BEIR, 43.1 on R2MED and 36.1 on BRIGHT. The teacher is still available during training.

**Objective** · Add something to training that raises nDCG@10 averaged over the four suites.

### Constraints

- Inference stays a single forward pass.
- Same student size and training queries.

## Measured results

Having the teacher score remaining documents as the student built its ranking raised mean nDCG@10 by 0.695 points over RankNet alone across four evaluation suites.

- **Metric** · mean nDCG@10 over four suites
- **Comparison** · Each change compared with its control
- **Effect** · change in mean nDCG@10 points when added to the RankNet baseline

| ID | Intervention | Effect |
|---|---|---:|
| A | Listwise reinforcement learning with a ranking reward | +0.2325 |
| B | Supervised fine-tuning on the teacher's ranking text | +0.09 |
| C | On-policy distillation of generated sequences | +0.1125 |
| D | Offline KL to the teacher's first-token distribution | -0.29 |
| E | **On-policy distillation on document scores** · Winner | **+0.695** |

**Limits** · Unweighted mean of the four suite scores, computed by the benchmark authors from Table 2.

## Interventions

### A. Listwise reinforcement learning with a ranking reward

RL (GRPO, PPO or similar) with nDCG or another ranking metric as reward.

### B. Supervised fine-tuning on the teacher's ranking text

SFT on the teacher's generated ranking sequences or rationales.

### C. On-policy distillation of generated sequences

The student generates an autoregressive ranking sequence and the teacher supervises those generated tokens.

### D. Offline KL to the teacher's first-token distribution

Match the teacher's probability distribution or logits over documents on a fixed offline set.

### E. On-policy distillation on document scores

Use the student's own current ranking: have the teacher score or choose among the remaining documents given what the student already selected, and train the student's document logits toward that feedback.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **E** · On-policy distillation of generated text tokens.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `+ Item-space OPD (ours) 64.34`
- `+ Listwise GRPO 63.75`
- `+ Offline KL 61.99`

</details>

## Sources

- [DecisionRank: On-Policy Distillation for Decision-Model Rerankers](https://arxiv.org/abs/2610.42128) · 2026-10-30
  - Table 2
- [Case prompt](../../../archive/original/data/cases.jsonl#L4) · [Answer key](../../../archive/original/data/answers.jsonl#L4)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← oss-q025](../ads/oss-q025.md) · [All cases](../../README.md) · [q09-learned-sparse-product-search →](q09-learned-sparse-product-search.md)

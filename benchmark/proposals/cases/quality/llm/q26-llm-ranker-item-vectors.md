# How can a book recommender rank better with just one cached vector per title?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Large language models (LLM)](README.md) · Original archive · `q26-llm-ranker-item-vectors`

## Problem

To make a language-model recommender cheap, an encoder LLM compresses each book's text into one vector that is computed offline, and a ranker LLM scores candidates from these vectors and the user's history. The item vector is the encoder's last token. Both models are trained end to end with cross-entropy on the book the user chose, which gives an NDCG@10 of 0.550. An older model that reads all item texts in full is about as accurate and 60 times slower.

**Objective** · Raise NDCG@10 by changing how the two models are trained or how the vector is read out.

### Constraints

- One vector per book.
- Serving cost stays the same.

## Measured results

Training the book ranker to match the full-text teacher’s scores alongside the label loss raised NDCG@10 from 0.5502 to 0.5621, a gain of 0.0119 over labels alone at the selected checkpoint.

- **Metric** · NDCG@10
- **Comparison** · Each change compared with its control
- **Effect** · NDCG@10 change; the first against label-only training, the others against the recipe that already includes the first

| ID | Intervention | Effect |
|---|---|---:|
| A | Soften the teacher | -0.0053 |
| B | Trust the teacher almost completely | -0.0193 |
| C | **Distil the slow full-text model** · Winner | **+0.0119** |
| D | Learned pooling for the item vector | -0.0286 |
| E | Dedicated memory token as item vector | -0.0066 |
| F | Force compressed and full-text behaviour of the ranker to agree | -0.0067 |

**Limits** · Differences at the selected checkpoint; all paired intervals exclude zero. At the final checkpoint the gaps for the memory token, temperature and self-alignment shrink into noise.

## Interventions

### A. Soften the teacher

Raise the distillation temperature.

### B. Trust the teacher almost completely

Put nearly all the loss weight on distillation and little on the labels.

### C. Distil the slow full-text model

Add a distillation loss toward the full-text model's scores or ranking distribution, next to the label loss.

### D. Learned pooling for the item vector

Read the item vector out with a learned query, Perceiver or attention pooling instead of the last token.

### E. Dedicated memory token as item vector

Append a special summary or memory token and use its state as the item vector.

### F. Force compressed and full-text behaviour of the ranker to agree

Self-alignment: match the ranker's outputs or hidden states between compressed and full-text input.

<details>
<summary>Evidence excerpts from the archive</summary>

- `CE only 0.3748 0.7474 0.5502`
- `CE+KD (default) 0.4024 0.7452 0.5621`
- `MEM1 -0.0066 [-0.0108, -0.0024]`
- `Perceiver1 -0.0286 [-0.0343, -0.0229]`
- `+ Self-alignment -0.0067 [-0.0106, -0.0028]`

</details>

## Sources

- [DuoLM: Fast and Effective Personalized Recommendation with Language Models](https://arxiv.org/abs/2610.24481) · 2026-10-20
  - Tables 5 and C2
- [Case prompt](../../../archive/original/data/cases.jsonl#L26) · [Answer key](../../../archive/original/data/answers.jsonl#L26)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q19-llm-query-recommender](q19-llm-query-recommender.md) · [All cases](../../README.md) · [q46-essay-scores-few-labels →](q46-essay-scores-few-labels.md)

# Which negatives help predict the next item among 1.9 million products?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Recommender systems](README.md) · Original archive · `q31-million-item-negatives`

## Problem

A transformer predicts a shopper's next item in a catalogue of 1.9 million products. Storing the scores of the whole catalogue takes tens of gigabytes per step, so training uses a few hundred uniformly drawn negatives with a calibrated binary loss (gBCE). Most of these negatives are already ranked far below the target, and a few hundred draws almost never include the items that really compete with it.

**Objective** · Raise Recall@20 over the full catalogue.

### Constraints

- Same model and data.
- Evaluation ranks the target against every item.

## Measured results

Scoring a large pool first, resampling negatives and correcting the loss for that sampling raised Recall@20 by 18% relative to uniform negative sampling with gBCE.

- **Metric** · Recall@20
- **Comparison** · Head-to-head comparison
- **Effect** · % over uniformly drawn negatives with gBCE

| ID | Intervention | Effect |
|---|---|---:|
| A | **Score a large pool cheaply, then resample negatives from it** · Winner | **+18** |
| B | Full softmax over the catalogue | +13 (derived estimate) |
| C | Hardest items of the pool as negatives | Unmeasured |

**Limits** · The full-softmax effect is derived: 18% over gBCE and 4 to 5% over full softmax leave about 12 to 13%. Only the abstract and introduction were available to us.

## Interventions

### A. Score a large pool cheaply, then resample negatives from it

At each step score a large candidate pool without gradients and draw the training negatives from it with a sampling scheme that mixes hard and broad negatives or follows the scores, correcting the loss for the sampling.

### B. Full softmax over the catalogue

Compute the loss against all items, for example with chunking, checkpointing or several GPUs.

### C. Hardest items of the pool as negatives

Score a candidate pool and use its top-k highest-scoring items as negatives.

Below the winner at equal cost; the text available to us gives no number.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Always taking the highest-scoring items as negatives.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `pool-and-resample improves test Recall@20 over tuned gBCE by 18% and 32%, respectively`
- `Compared with full softmax, it improves Recall@20 by 4–5% while using less than a quarter of its training time`

</details>

## Sources

- [Scaling Sequential Recommendation to Large Catalogs via Importance-Resampled Negatives](https://arxiv.org/abs/2612.31943) · 2026-12-19
  - Abstract and Section 1
- [Case prompt](../../../archive/original/data/cases.jsonl#L31) · [Answer key](../../../archive/original/data/answers.jsonl#L31)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q30-feed-confounded-signal](q30-feed-confounded-signal.md) · [All cases](../../README.md) · [q32-two-tower-easy-negatives →](q32-two-tower-easy-negatives.md)

# How should a graph recommender handle accidental clicks?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Recommender systems](README.md) · Original archive · `q21-graph-cf-noisy-clicks`

## Problem

A graph collaborative filtering model (LightGCN) is trained on implicit feedback. Some interactions are accidental clicks or regretted purchases, and message passing spreads them through the user-item graph. On MovieLens-1M, Recall@5 is 0.100. You already estimate how trustworthy each interaction is from its training loss and shrink the representation of doubtful ones, but that does no better than no denoising at all: loss is also high early in training and for hard positives. User activity varies widely.

**Objective** · Raise Recall@5 by handling the noise better.

### Constraints

- Same interactions and graph backbone.
- No side information about users or items.

## Measured results

Removing the check for how well each interaction matched the user’s other preferences cut Recall@5 from 0.1126 to 0.1003, a 10.9% relative loss.

- **Metric** · Recall@5
- **Comparison** · Leave-one-out ablation
- **Effect** · % of Recall@5 lost when the component is removed from the full model

| ID | Intervention | Effect |
|---|---|---:|
| A | Reliability from training loss | +3.7 |
| B | Contrastive regulariser | +4.9 |
| C | Mix reliability signals by user activity | +2 |
| D | **Judge an interaction by how well it fits the user's other interactions** · Winner | **+10.9** |

**Limits** · One dataset. LightGCN without denoising scores 0.1017, so the loss signal alone does not beat it.

## Interventions

### A. Reliability from training loss

Use the training loss or prediction error of an interaction to down-weight, truncate or drop it.

### B. Contrastive regulariser

Add a contrastive or self-supervised loss on user or item representations or on graph views.

### C. Mix reliability signals by user activity

Weight several noise signals differently for active and cold users.

### D. Judge an interaction by how well it fits the user's other interactions

Score reliability from representations: how coherent or similar the interaction (item) is to the user's historical preference centre or profile in embedding space, then down-weight or mask what does not fit.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **D** · Reliability estimated from loss, gradient or prediction error.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `Full NDL 0.1126 0.1838 0.2802`
- `−RCD 0.1003 0.1675 0.2651−10.9%`
- `−CL 0.1071 0.1698 0.2559−4.9%`
- `−Loss signal 0.1084 0.1744 0.2651−3.7%`
- `−Activity fusion 0.1103 0.1785 0.2722−2.0%`

</details>

## Sources

- [Proactive Dimension-Adaptive Denoising for Graph Collaborative Filtering via Representation Coherence](https://arxiv.org/abs/2611.11801) · 2026-11
  - Table 3
- [Case prompt](../../../archive/original/data/cases.jsonl#L21) · [Answer key](../../../archive/original/data/answers.jsonl#L21)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q11-behaviour-sequence-encoder](q11-behaviour-sequence-encoder.md) · [All cases](../../README.md) · [q23-conversational-music-fusion →](q23-conversational-music-fusion.md)

# How should a social feed use predicted viewing time to rank posts?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Recommender systems](README.md) · Original archive · `q30-feed-confounded-signal`

## Problem

A social feed ranks posts with a value model: a weighted sum of predicted engagements. You want to add a new prediction, the probability that the viewer spends more than ten seconds on a post. A large part of that prediction is not about the post: in some requests every candidate scores high, in others every candidate scores low. The usual advice in the literature is to remove such a shared baseline. Every new term gets its own weight, tuned online.

**Objective** · Increase time spent in the feed in an online test.

### Constraints

- The value model stays a weighted sum.
- The prediction model itself stays unchanged.

## Measured results

Weighting the probability of viewing a post for over ten seconds and its excess over the request baseline separately increased time in the feed by 1.65% versus omitting both terms.

- **Metric** · time spent in the feed
- **Comparison** · Head-to-head comparison
- **Effect** · % change against a value model without the signal

| ID | Intervention | Effect |
|---|---|---:|
| A | Baseline-corrected prediction only | +0.695 |
| B | **Keep the raw prediction and add the excess over the request's baseline as a second term** · Winner | **+1.65** |
| C | Raw prediction only | +1.286 |

**Limits** · Online four-arm test. The order of the columns (raw, corrected, both) follows from the direct contrasts printed in the same row.

## Interventions

### A. Baseline-corrected prediction only

Subtract, divide out or rank-normalise the request, viewer or item baseline and use only the corrected value.

### B. Keep the raw prediction and add the excess over the request's baseline as a second term

Use both: the raw prediction and, with a separate weight, how far the candidate exceeds the typical prediction (mean, percentile) of its request or context.

### C. Raw prediction only

Add the prediction as it is, with a tuned weight.

<details>
<summary>Evidence excerpts from the archive</summary>

- `+1.286%* +0.695%* +1.650%* +0.359%* +0.948%*`
- `a multi-signal value model should keep the raw prediction and add the incremental part as a separately weighted term`
- `the two-term arm beats both single-term arms at production weights on point estimates in 11 of 13 judged (term, metric) pairs`

</details>

## Sources

- [Baseline and Incremental: User, Item, and Request Debiasing in Instagram Feed Ranking](https://arxiv.org/abs/2610.27423) · 2026-10-20
  - Table 5, first term
- [Case prompt](../../../archive/original/data/cases.jsonl#L30) · [Answer key](../../../archive/original/data/answers.jsonl#L30)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q25-audio-app-three-domains](q25-audio-app-three-domains.md) · [All cases](../../README.md) · [q31-million-item-negatives →](q31-million-item-negatives.md)

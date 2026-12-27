# How can an ad model learn when conversion labels take up to 12 days to arrive?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Ads and click prediction](README.md) · Original archive · `q08-delayed-conversions`

## Problem

You predict conversions after ad clicks. Conversions can arrive up to 12 days later, so the team trains only on clicks old enough for the label to be final. About half of the observations in the training window are not mature yet and are thrown away. The model is an MLP over categorical embeddings and numeric features. Relative cross-entropy (RCE, higher is better) is 28.9 and predictions miss the true base rate by 3.4 points on average. Denser engagement signals are logged for the same clicks.

**Objective** · Raise RCE on the next days' traffic.

### Constraints

- Same features and model size class.
- The model is retrained on a schedule.

## Measured results

The benchmark accepts two winners. Against training on mature labels alone, weighting recent clicks gained 7.477 RCE points and separate prediction heads for each delay window gained 7.402.

- **Metric** · RCE
- **Comparison** · Each change compared with its control
- **Effect** · RCE points over the mature-labels-only model

| ID | Intervention | Effect |
|---|---|---:|
| A | Auxiliary task on denser engagement signals | +0.619 |
| B | Entire-space click-and-conversion multitask | +1.309 |
| C | **Importance weighting of fresh, not-yet-converted clicks** · Winner | **+7.477** |
| D | **Heads per elapsed-delay window on fresh data** · Winner | **+7.402** |

**Limits** · The first two are 0.08 apart with fold standard deviations near 1, so both count as winners.

## Interventions

### A. Auxiliary task on denser engagement signals

Add an auxiliary prediction of a denser engagement signal on a shared trunk.

### B. Entire-space click-and-conversion multitask

ESMM-style joint modelling over all impressions or of click and conversion together.

### C. Importance weighting of fresh, not-yet-converted clicks

Train on fresh data and correct the unobserved positives with importance weights, a delay model or a similar delayed-feedback loss (e.g. FSIW, delayed feedback model).

### D. Heads per elapsed-delay window on fresh data

Use not-yet-mature clicks by training several heads or targets, one per time-since-click window, each on the samples observable for that window.

<details>
<summary>Evidence excerpts from the archive</summary>

- `0.1222(0.0094) 36.282(0.895)`
- `0.1221(0.0086) 36.357(1.025)`
- `0.1362(0.0065) 28.880(2.098)`
- `0.1350(0.0052) 29.499(2.874)`

</details>

## Sources

- [MTL-MHOL: Predicting Online Conversions under Delayed Feedback and Data Sparsity](https://arxiv.org/abs/2611.30648) · 2026-11-23
  - Table 1, Criteo columns
- [Case prompt](../../../archive/original/data/cases.jsonl#L8) · [Answer key](../../../archive/original/data/answers.jsonl#L8)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q05-ctr-saturated-architecture](q05-ctr-saturated-architecture.md) · [All cases](../../README.md) · [q16-noisy-conversion-labels →](q16-noisy-conversion-labels.md)

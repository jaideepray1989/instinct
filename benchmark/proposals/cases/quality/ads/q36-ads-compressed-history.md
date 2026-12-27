# How can compressed user histories improve display ad click prediction?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Ads and click prediction](README.md) · Original archive · `q36-ads-compressed-history`

## Problem

A display-ads click model must answer within a few hundred milliseconds. Each user's long history is compressed offline, recent events are encoded at request time, and both feed a user tower. The ad has its own tower, and the score is the dot product of the two. Normalised entropy (NE) is 0.720; on this test set a relative change of 0.1% is significant. Many impressions without a click were probably never seen by the user.

**Objective** · Lower normalised entropy.

### Constraints

- History is compressed offline and reused for all candidates.
- Same latency budget; a moderate increase in GPUs is acceptable.

## Measured results

Letting each ad attend to stored history tokens and distilling a larger teacher together reduced normalized entropy by 0.814% relative to the two-tower dot-product model.

- **Metric** · normalised entropy
- **Comparison** · Each change compared with its control
- **Effect** · % relative reduction in NE

| ID | Intervention | Effect |
|---|---|---:|
| A | More stored history tokens | +0.075 |
| B | Soften the label of impressions without a click | +0.179 |
| C | Deeper history encoders | +0.245 |
| D | **Let each ad attend to the stored history** · Winner | **+0.814** |

**Limits** · The winner's figure also includes distillation from a larger teacher, which the source does not separate. The other effects are measured on top of the winning design.

## Interventions

### A. More stored history tokens

Raise the number of compressed tokens per user, for example from 8 to 32.

### B. Soften the label of impressions without a click

Label smoothing on negatives only, or otherwise treating unclicked impressions as uncertain.

### C. Deeper history encoders

Add layers to the encoders that process the history.

### D. Let each ad attend to the stored history

Store the compressed history as several tokens and score each candidate ad with cross-attention to them (target attention) instead of a dot product of two towers.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **D** · Distillation from a larger model alone.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `It scores ads with a dot product between the two tower outputs`
- `X-split ARGUS 0.7146 +0.814 71.6`
- `K = 32 0.7149 +0.075`
- `L = 10 0.7137 +0.245`
- `Smoothed negatives 0.7155 +0.179`

</details>

## Sources

- [X-split Argus: Learning Reusable History Tokens for Efficient CTR Prediction](https://arxiv.org/abs/2611.24283) · 2026-11-18
  - Tables 2, 3 and 4
- [Case prompt](../../../archive/original/data/cases.jsonl#L36) · [Answer key](../../../archive/original/data/answers.jsonl#L36)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q35-search-ads-ambiguous-queries](q35-search-ads-ambiguous-queries.md) · [All cases](../../README.md) · [oss-q018 →](oss-q018.md)

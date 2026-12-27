# What improves deep attention over shopper histories at a fixed compute budget?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Ads and click prediction](README.md) · Original archive · `q24-ctr-history-depth`

## Problem

The click model of a large shopping search engine reads long behaviour histories with stacked cross-attention: in every layer a few request and candidate tokens query the user's behaviour tokens, so compute grows linearly with history length. Depth has stopped paying off. Going from 4 to 16 layers added 0.29 AUC points, but going from 16 to 28 layers adds only 0.02. Every layer computes its keys and values from the same embedded behaviour sequence.

**Objective** · Make AUC grow again at the compute of the 16-layer model.

### Constraints

- Compute stays linear in history length.
- One request scores thousands of candidates.

## Measured results

At similar compute, six layers that updated behavior tokens using the request beat a 16-layer stack that reused unchanged history by 0.15 AUC percentage points.

- **Metric** · AUC (percentage points)
- **Comparison** · Head-to-head comparison
- **Effect** · AUC points over a 16-layer cross-attention stack

| ID | Intervention | Effect |
|---|---|---:|
| A | **Let the behaviour sequence itself change from layer to layer** · Winner | **+0.15** |
| B | Update behaviour tokens with a feed-forward layer only | Unmeasured |
| C | Stack more cross-attention layers | +0.02 |

**Limits** · The winner's effect is a 6-layer model with sequence updates (+0.439 over the 4-layer stack) against the 16-layer stack (+0.288) at about 31 GFLOPs per sample.

## Interventions

### A. Let the behaviour sequence itself change from layer to layer

Update the behaviour tokens between layers by letting them attend to request (or candidate) tokens, so that each layer reads a refined sequence.

### B. Update behaviour tokens with a feed-forward layer only

Transform each behaviour token between layers with an MLP, without attention to the request.

At four layers this lost 0.30 points against the update with attention.

### C. Stack more cross-attention layers

Make the current design deeper.

28 layers, about 1.7 times the compute.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Only a per-token feed-forward update, or more read layers over the same sequence.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `growing a cross-attention stack from 16 to 28 layers adds only 0.02 percentage points (pt) of AUC`
- `At comparable forward FLOPs, DNA improves AUC over cross-attention stacks by 0.08 to 0.26pt`
- `retaining only its FFN loses 0.30pt`
- `16 +0.288 22 +0.299 28 +0.306`

</details>

## Sources

- [DNA: Unlocking Depth Scaling in CTR Models](https://arxiv.org/abs/2611.25659) · 2026-11
  - Tables 1 and 2
- [Case prompt](../../../archive/original/data/cases.jsonl#L24) · [Answer key](../../../archive/original/data/answers.jsonl#L24)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q22-ctr-content-features](q22-ctr-content-features.md) · [All cases](../../README.md) · [q35-search-ads-ambiguous-queries →](q35-search-ads-ambiguous-queries.md)

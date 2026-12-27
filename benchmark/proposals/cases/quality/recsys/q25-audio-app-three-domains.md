# How can one model improve recommendations for songs, playlists and podcasts?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Recommender systems](README.md) · Original archive · `q25-audio-app-three-domains`

## Problem

An audio app recommends songs, playlists and podcasts to 3.6 million users with one sequential model that has a behaviour sequence per domain: 297 million song, 166 million playlist and 76 million podcast interactions. Items are known to the model only by learned ids. Songs dominate the shared parameters, and the smaller domains suffer. Items that are closely related but live in different domains rarely share users, so nothing pulls their ids together. Cover art and audio exist for every item.

**Objective** · Raise NDCG@10 in all three domains.

### Constraints

- One shared model for retrieval.
- Same interaction data.

## Measured results

Removing item content representations from the full model reduced NDCG@10 by 18.7% on average across songs, playlists and podcasts.

- **Metric** · NDCG@10, mean relative change over songs, playlists and podcasts
- **Comparison** · Leave-one-out ablation
- **Effect** · % of NDCG@10 lost when the component is removed, averaged over the three domains

| ID | Intervention | Effect |
|---|---|---:|
| A | Keep shared and domain-specific preferences apart by orthogonality | +6.8 |
| B | Domain-adversarial training of the shared part | +5.5 |
| C | **Describe items by their content as well as by id** · Winner | **+18.7** |

**Limits** · Averages computed by the benchmark authors from the table. The content stream matters most in each of the three domains.

## Interventions

### A. Keep shared and domain-specific preferences apart by orthogonality

Split the user representation into shared and per-domain parts and penalise overlap between them.

### B. Domain-adversarial training of the shared part

Train the shared representation so that a classifier cannot tell which domain it came from.

### C. Describe items by their content as well as by id

Add image, audio or text (multimodal) representations of the items, continuous or as shared semantic codes.

<details>
<summary>Evidence excerpts from the archive</summary>

- `Full CAMAR 0.0376 0.0542 0.0261 0.0314 0.0398 0.0636 0.0259 0.0335 0.2622 0.3308 0.1963 0.2185`
- `w/o Ortho 0.0359 0.0518 0.0251 0.0303 0.0356 0.0594 0.0232 0.0309 0.2386 0.3010 0.1786 0.1988`
- `w/o Adv 0.0356 0.0515 0.0248 0.0299 0.0371 0.0610 0.0241 0.0319 0.2438 0.3076 0.1826 0.2032`
- `w/o Multi-modal 0.0331 0.0477 0.0227 0.0273 0.0318 0.0508 0.0206 0.0266 0.2063 0.2601 0.1523 0.1695`

</details>

## Sources

- [Multi-Modal Causal Disentanglement for Multi-Domain Sequential Audio Recommendation](https://arxiv.org/abs/2611.33628) · 2026-11-25
  - Table IV
- [Case prompt](../../../archive/original/data/cases.jsonl#L25) · [Answer key](../../../archive/original/data/answers.jsonl#L25)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q23-conversational-music-fusion](q23-conversational-music-fusion.md) · [All cases](../../README.md) · [q30-feed-confounded-signal →](q30-feed-confounded-signal.md)

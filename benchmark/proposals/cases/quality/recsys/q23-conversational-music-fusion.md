# How should a conversational music system combine 14 ranked track lists?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Recommender systems](README.md) · Original archive · `q23-conversational-music-fusion`

## Problem

In a recommender challenge you return 20 music tracks for each turn of a dialogue. Fourteen retrievers (lexical, semantic, listening history, co-occurrence) each propose candidates, and the right track is in their union far more often than in any single list. The union is ordered by reciprocal-rank fusion with equal weights, which gives nDCG@20 of 0.172 on the development set. For every candidate you know which retrievers returned it, at which rank and with which score. Labelled training conversations exist, and so do other public collections of track sequences.

**Objective** · Raise nDCG@20.

### Constraints

- The retrievers stay as they are.

## Measured results

A trained reranker using each retriever’s ranks and scores plus conversation and track features beat reciprocal rank fusion by 0.0279 nDCG@20. Retriever features alone gained 0.0154.

- **Metric** · nDCG@20
- **Comparison** · Head-to-head comparison
- **Effect** · nDCG@20 over reciprocal-rank fusion

| ID | Intervention | Effect |
|---|---|---:|
| A | **Learned reranker that sees each retriever's rank and score** · Winner | **+0.0279** |
| B | Learned reranker on conversation and track features only | +0.0117 |
| C | Change the fusion constant | +0.0023 |
| D | Add outside track sequences | +0.0005 |

**Limits** · Third place overall. The fusion-constant effect is the best of four values on the same development set.

## Interventions

### A. Learned reranker that sees each retriever's rank and score

Train a learning-to-rank model (for example boosted trees with a LambdaRank loss) on the pooled candidates, with the retrievers' ranks, scores or presence among its features.

With the retriever features alone: +0.0154.

### B. Learned reranker on conversation and track features only

Train a ranking model on features of the conversation and the track, without the retrievers' ranks and scores.

### C. Change the fusion constant

Tune the constant k of reciprocal-rank fusion.

### D. Add outside track sequences

Use external playlists, sessions or other track sequences for co-occurrence or transition signals.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Rerankers that ignore which retriever returned a candidate.
- **B** · Reading the text with a large language model or cross-encoder.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `RRF reaches 0.1715`
- `nDCG@20 spans 0.1706–0.1738`
- `Context–track only 0.0676 0.1610 0.1832`
- `Per-retriever only 0.0709 0.1661 0.1869`
- `Full, without TPD1 0.0761 0.1765 0.1989`
- `0.0279 for Full minus RRF (95% CI [0.0237, 0.0322])`

</details>

## Sources

- [A Practical Multi-Source Pipeline for Conversational Music Recommendation in the RecSys Challenge 2026](https://doi.org/10.1145/3842413.3842416) · 2026-10-02
  - Table 4 and Section 4.2
- [Case prompt](../../../archive/original/data/cases.jsonl#L23) · [Answer key](../../../archive/original/data/answers.jsonl#L23)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q21-graph-cf-noisy-clicks](q21-graph-cf-noisy-clicks.md) · [All cases](../../README.md) · [q25-audio-app-three-domains →](q25-audio-app-three-domains.md)

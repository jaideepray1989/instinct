# How can a generative retriever find more long-tail items at the same beam width?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Generative retrieval and recommendation (GR)](README.md) · Original archive · `q03-generative-retrieval-tail`

## Problem

A generative retrieval recommender gives every item a multi-token semantic id built by residual quantisation, and a decoder generates ids with beam search. An item is returned only when the decoder emits its complete id. Overall Recall@200 is about 21%, but Recall@200 on long-tail items is about 7%, and more than a third of long-tail items are never exposed at all. Item popularity and a user embedding are available at decoding time.

**Objective** · Raise Recall@200 on long-tail items.

### Constraints

- Do not hurt overall recall.
- Do not simply enlarge the beam.

## Measured results

Requiring exact item IDs instead of accepting partial matches cut long-tail Recall@200 from 20.54% to 6.97%, a loss of 13.57 percentage points.

- **Metric** · long-tail Recall@200 (%)
- **Comparison** · Leave-one-out ablation
- **Effect** · points of long-tail Recall@200 lost when the component is removed from the full method

| ID | Intervention | Effect |
|---|---|---:|
| A | Parallel instead of residual id tokens | +3.55 |
| B | Guide the beam with user-item semantic similarity | +1.28 |
| C | **Accept partially matching ids** · Winner | **+13.57** |
| D | Popularity calibration during decoding | +1.78 |

**Limits** · Full method reaches 20.54 on the tail. The situation's 7% and 21% are the variant without partial matching.

## Interventions

### A. Parallel instead of residual id tokens

Build ids from independent subspaces or parallel codebooks so tokens do not depend on each other, instead of sequential residual codes.

### B. Guide the beam with user-item semantic similarity

Add a user-embedding or semantic-alignment score to steer which prefixes survive in the beam.

### C. Accept partially matching ids

Map a generated id to items whose ids agree on most, not all, positions (tolerate a few mismatched tokens or match on prefixes/subsets) and rank those items.

### D. Popularity calibration during decoding

Debias beam scores by item or prefix popularity while decoding.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **C** · Constraining decoding to valid ids only.
- **D** · Re-weighting the training loss by popularity.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `partial matching 6.82 6.97 6.97 -66.1`
- `w/ sequential SIDs 7.68 11.37 16.99 -17.3`
- `w/o popularity calibration 6.47 12.58 18.76 -8.7`

</details>

## Sources

- [ReSID: Rethinking Long-Tail Retrieval in Generative Recommendation through item Reachability](https://arxiv.org/abs/2611.16404) · 2026-11-12
  - Table 2, tail rows
- [Case prompt](../../../archive/original/data/cases.jsonl#L3) · [Answer key](../../../archive/original/data/answers.jsonl#L3)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← oss-q004](../slm/oss-q004.md) · [All cases](../../README.md) · [q10-discovery-generative-retrieval →](q10-discovery-generative-retrieval.md)

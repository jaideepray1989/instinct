# How can a personalized search model retrieve more relevant documents in its top ten?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Generative retrieval and recommendation (GR)](README.md) · Original archive · `q20-personalised-search-generation`

## Problem

A generative retriever answers personalised search. It reads the query and the user's own past clicks and generates the short semantic id of a document. The id tokenizer and the generator are trained end to end on a public query log, and Recall@10 is 69.9%. The query is just another piece of input text. Many queries are rare, and the generated ids drift toward patterns that are frequent in the log instead of what the query asks for. The click log of all users is available for training and at serving time.

**Objective** · Raise Recall@10.

### Constraints

- Keep the end-to-end generative model.
- No extra labelled data.

## Measured results

Adding what other users clicked for the same query to the user’s own history raised Recall@10 from 69.88% to 77.44%. This first step contributed 7.56 percentage points.

- **Metric** · Recall@10 (%)
- **Comparison** · Successive changes in a pipeline
- **Effect** · points gained by each change, added in sequence

| ID | Intervention | Effect |
|---|---|---:|
| A | **Feed what other users clicked for the same query** · Winner | **+7.56** |
| B | Condition decoding attention on the query | +0.15 |
| C | Contrastive query-document alignment loss | +0.11 |
| D | Enrich rare queries | +0.29 |

**Limits** · Added in the order: other users' clicks, alignment loss, rare queries, attention. The last three are therefore measured on top of the winner.

## Interventions

### A. Feed what other users clicked for the same query

Add query-level behaviour from the log to the input: the documents that all users clicked after the same (or a similar) query, as a sequence or representation next to the user's own history.

### B. Condition decoding attention on the query

Modulate, gate or bias the decoder's attention with the query while ids are generated.

### C. Contrastive query-document alignment loss

Auxiliary contrastive or alignment loss between the query and the target document or its id representation.

### D. Enrich rare queries

Oversample, augment or synthesise training data for long-tail queries.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Using only this user's own history, or filtering that history by the query.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `ETEGRec-Q 69.88 66.35 65.21`
- `ETEGRec-Q+QBR 77.44 73.87 72.70`
- `ETEGRec-Q+QBR+QSA 77.55 73.98 72.81`
- `ETEGRec-Q+QBR+QSA+LQE 77.84 74.24 73.06`
- `ETEGRec-Q+QBR+QSA+LQE+QAM 77.99 74.33 73.13`

</details>

## Sources

- [IntentGR: Enhancing Intent for End-to-End Personalized Generative Retrieval in Search](https://arxiv.org/abs/2611.22788) · 2026-11-17
  - Table 4
- [Case prompt](../../../archive/original/data/cases.jsonl#L20) · [Answer key](../../../archive/original/data/answers.jsonl#L20)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q18-rl-hurts-generative-search](q18-rl-hurts-generative-search.md) · [All cases](../../README.md) · [q27-one-pass-codes-hard-labels →](q27-one-pass-codes-hard-labels.md)

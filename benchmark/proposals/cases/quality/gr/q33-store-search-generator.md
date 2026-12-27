# How can one-step product ID generation return more relevant search results?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Generative retrieval and recommendation (GR)](README.md) · Original archive · `q33-store-search-generator`

## Problem

Product search on a large commerce platform is served by a 2.6B language model that maps a query to three-part semantic ids. To meet the latency budget it predicts the whole id in one step and decodes with a beam of 100. Products come back in the order of the generator's own scores. OneDCG@10, the judged relevance of the top ten, is 0.280. Predicting the id token by token is slower and gives 0.308. Purchase logs and a relevance judge are available.

**Objective** · Raise OneDCG@10.

### Constraints

- Keep predicting the id in one step.
- A small amount of extra latency is acceptable.

## Measured results

Widening the beam from 100 to 250 and using a trained reranker raised OneDCG@10 from 0.2804 to 0.3365, a gain of 0.0561 over the original generator alone.

- **Metric** · OneDCG@10
- **Comparison** · Each change compared with its control
- **Effect** · OneDCG@10 change; each change against its own control

| ID | Intervention | Effect |
|---|---|---:|
| A | Learned neural tokenizer for the ids | -0.0286 |
| B | Pre-train on product attribute data | +0.0058 |
| C | Train search and recommendation together | +0.0022 |
| D | Warm up the new id embeddings first | +0.0016 |
| E | Wider beam only | +0.0007 |
| F | **Re-score the generated candidates with a learned ranker** · Winner | **+0.0561** |
| G | Mix in general text | -0.0005 |

**Limits** · The tables use different evaluation protocols and training lengths, so only the sign and rough size of the smaller effects are comparable.

## Interventions

### A. Learned neural tokenizer for the ids

Build the ids with an RQ-VAE instead of residual k-means.

### B. Pre-train on product attribute data

Add product attributes (category, brand, properties) to the generator's training data.

### C. Train search and recommendation together

Add recommendation or behaviour data to the search model's training mix.

### D. Warm up the new id embeddings first

Train only the embeddings of the new id tokens in a first stage, then the whole model.

### E. Wider beam only

Decode with a larger beam and keep the generator's own order.

### F. Re-score the generated candidates with a learned ranker

Let the generator return a wider candidate set and have a separate learned ranking model or head order it.

### G. Mix in general text

Replay general-domain text, code or maths during training.

<details>
<summary>Evidence excerpts from the archive</summary>

- `Multi-token prediction $100$ $0.2804$ $0.2839$ Multi-token prediction $250$ $0.2811$ $0.2840$ Multi-token prediction + ranker $250$ 0.3365 0.3450`
- `No product attribute data $0.2818$ $0.3250$ 0.2099`
- `No recommendation data $0.2854$ $0.3263$`
- `No embedding alignment $0.2860$ $0.3268$ $0.2067$`
- `Replay $0.2871$ $0.3276$ $0.2027$ 0.3185`
- `$69.1$ $6.25$ $0.3518$`
- `$35.3$ $8.32$ $0.3804$`

</details>

## Sources

- [Generative Search and Recommendation at Shopify](https://arxiv.org/abs/2611.08804) · 2026-11-05
  - Tables 1, 3, 6, 8, 9 and 11
- [Case prompt](../../../archive/original/data/cases.jsonl#L33) · [Answer key](../../../archive/original/data/answers.jsonl#L33)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q27-one-pass-codes-hard-labels](q27-one-pass-codes-hard-labels.md) · [All cases](../../README.md) · [q34-one-pass-genrec-interests →](q34-one-pass-genrec-interests.md)

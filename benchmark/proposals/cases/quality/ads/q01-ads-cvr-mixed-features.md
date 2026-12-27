# What improves post-click conversion prediction with mixed ad features?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Ads and click prediction](README.md) · Original archive · `q01-ads-cvr-mixed-features`

## Problem

You own a post-click conversion (CVR) model for a large ads platform, trained on 34.8M click records. One model jointly encodes multi-domain user behaviour sequences and multi-field non-sequential features. It is a hybrid transformer: each behaviour domain has its own sequence stream, non-sequential fields become a handful of tokens, attention blocks mix the two, and a pooled readout predicts conversion. Categorical ids go through embeddings. The user-side and item-side dense fields (raw statistics and pretrained vectors, some columns reaching 1e9) are each collapsed into a few tokens by one linear projection. Dense weights are trained with AdamW and no weight averaging is used. Leaderboard AUC on a held-out set is about 0.813; differences below 0.0004 are seed noise.

**Objective** · Raise held-out AUC as much as possible.

### Constraints

- One model at serving time, no ensembling.
- Same training data.

## Measured results

Removing the richer encoding of numeric features and pretrained vectors lowered test AUC by 0.009496, the largest drop among the nine ablations.

- **Metric** · test AUC
- **Comparison** · Leave-one-out ablation
- **Effect** · AUC drop when the component is removed from the full model

| ID | Intervention | Effect |
|---|---|---:|
| A | **Richer representation for dense/numeric features** · Winner | **+0.009496** |
| B | Time-gap embedding for behaviour events | +0.000215 |
| C | Weight averaging of dense weights | +0.000351 |
| D | Separate positive and negative behaviour signal | +0.000394 |
| E | Widen the backbone | +0.000319 |
| F | Regularise sparse id embeddings against memorisation | +0.00089 |
| G | Merge behaviour domains into one sequence stream | +0.000465 |
| H | Orthogonalised optimizer for dense weights | +0.002821 |
| I | Auxiliary self-supervised head on the sequence | +0.000004 |

**Limits** · Single-seed deltas; the source gives a seed band of +/-0.0004, so everything below the top three is within or next to noise.

## Interventions

### A. Richer representation for dense/numeric features

The main change is how existing numeric or dense features are encoded before they enter the model: splitting pooled dense fields into several tokens or groups, log or quantile transforms, normalisation, bucketising or numeric embeddings, separating raw statistics from pretrained vectors.

### B. Time-gap embedding for behaviour events

Encode recency or time gaps of behaviour events.

### C. Weight averaging of dense weights

EMA, SWA or similar averaging of dense weights along training.

### D. Separate positive and negative behaviour signal

A target-conditioned channel or tokens that separate converting from non-converting past behaviour.

### E. Widen the backbone

Increase model width, depth or overall parameter count.

### F. Regularise sparse id embeddings against memorisation

Regularise, re-initialise or otherwise restrain high-cardinality id embeddings so they memorise less.

### G. Merge behaviour domains into one sequence stream

Combine the per-domain behaviour sequences into a single stream processed by one backbone.

### H. Orthogonalised optimizer for dense weights

Replace AdamW on the dense weights with a Muon-style or otherwise orthogonalised/second-order optimizer.

### I. Auxiliary self-supervised head on the sequence

Masked-action or next-action auxiliary loss on the behaviour sequence.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Adding brand-new features, or changing only categorical-id embeddings.
- **C** · Ensembling separately trained models.
- **F** · Generic dropout on dense layers.
- **G** · Only making the sequences longer.
- **H** · Only tuning AdamW learning rate, warmup or weight decay.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `– dense-representation stack 0.818436 -0.009496`
- `– AMUSE optimizer (→ AdamW) 0.825111 -0.002821`
- `– MAM auxiliary head 0.827928 -0.000004`

</details>

## Sources

- [Dense Feature Representation over Sequence Modeling: A Solution to the KDD Cup 2026 UniRec Challenge](https://arxiv.org/abs/2609.19787) · 2026-09-17
  - Table 2
- [Case prompt](../../../archive/original/data/cases.jsonl#L1) · [Answer key](../../../archive/original/data/answers.jsonl#L1)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← oss-q024](../recsys/oss-q024.md) · [All cases](../../README.md) · [q02-sponsored-search-history →](q02-sponsored-search-history.md)

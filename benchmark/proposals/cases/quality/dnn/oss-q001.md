# Which model best predicts the next movie from a viewer’s last five rated films?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Deep neural network rankers (DNN)](README.md) · OSS experiments · `oss-q001`

## Problem

A movie service averages the last five item embeddings and uses a GELU user tower with a separate linear score for every movie. Movie titles are available. Any rating counts as an event.

**Objective** · Maximize validation NDCG@10 averaged over three training seeds.

### Constraints

- Use width 32, AdamW at 0.003, five epochs and the same five-event history.
- Score the full unseen catalog. Change the model family as a unit.

## Measured results

With **Shared title and ID tower**, mean NDCG@10 rose from 0.034674 to 0.065016. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · NDCG@10 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Mean history, one GELU layer, independent output table | 0.034673859 | — |
| A | Two-token item code | 0.041557593 | +0.006883734 |
| B | **Shared title and ID tower** · Winner | 0.065016355 | **+0.030342496** |

**Limits** · MovieLens 100K. Parameter counts and access to title information differ. This compares full starter designs.

## Interventions

### A. Two-token item code

Predict an ID-ordered group followed by a conditional slot from mean history.

### B. Shared title and ID tower

Add a linear projection of frozen MiniLM titles to item IDs on both sides and use a mean-history dot product.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · A flat item softmax or groups learned from text.
- **B** · A title-only model or title fusion just at inference.

</details>

## Paired observations

Real logged validation, no retraining. modelgrove/assets/memory-grid.jsonl.gz, dataset ml100k, (model, recipe or edit) in baseline then label order (('dnn', 0), ('gr', 0), ('slm', 0)), seeds (209, 331, 547). Five training epochs. Rank unseen items across the catalog for each user's penultimate timestamp group. Final group reserved for test.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 209 | 0.035756531 | 0.04561044 | 0.061015531 |
| 331 | 0.037105703 | 0.045645341 | 0.068979048 |
| 547 | 0.031159342 | 0.033416998 | 0.065054488 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/ranking.py#L95-L122) · `ranking.py` · `starter` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L1)
- [Case prompt](../../../oss/data/cases.jsonl#L1) · [Answer key](../../../oss/data/answers.jsonl#L1)

---

[← oss-q005](../gr/oss-q005.md) · [All cases](../../README.md) · [oss-q002 →](oss-q002.md)

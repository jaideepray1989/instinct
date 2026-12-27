# How can a two-token recommender improve instrument and accessory rankings?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Generative retrieval and recommendation (GR)](README.md) · OSS experiments · `oss-q003`

## Problem

An instrument catalog is indexed by a balanced 32-way coarse code followed by an item slot in ID order. Averages of five recent item vectors feed both predictors. Users may review tools and accessories in sequence.

**Objective** · Maximize validation NDCG@10 averaged over three training seeds.

### Constraints

- Keep the two-token factorization and full catalog scoring.
- Keep the history length, width 32 and AdamW learning rate 0.003.

## Measured results

With **Gated recurrent summary**, mean NDCG@10 rose from 0.030992 to 0.043575. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · NDCG@10 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | ID-order codes with mean history pooling | 0.030992314 | — |
| A | Semantic grouping | 0.028222556 | -0.002769758 |
| B | **Gated recurrent summary** · Winner | 0.043574961 | **+0.012582647** |

**Limits** · Amazon Musical Instruments. A GRU also adds parameters. Balanced title groups depend on the catalog snapshot.

## Interventions

### A. Semantic grouping

Assign balanced codes by title similarity instead of item ID order.

### B. Gated recurrent summary

Replace the mean with the last valid hidden state from a GRU.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Insert text vectors into the sequence encoder without changing the codes.
- **B** · Use an LSTM, a moving average or a GRU in the decoder only.

</details>

## Paired observations

Real logged validation, no retraining. modelgrove/assets/memory-grid.jsonl.gz, dataset instruments, (model, recipe or edit) in baseline then label order (('gr', 0), ('gr', 8), ('gr', 16)), seeds (209, 331, 547). Five training epochs. Rank unseen items across the catalog for each user's penultimate timestamp group. Final group reserved for test.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 209 | 0.032489212 | 0.021074604 | 0.044818572 |
| 331 | 0.030306347 | 0.028937346 | 0.043124736 |
| 547 | 0.030181384 | 0.034655716 | 0.042781575 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/ranking.py#L153-L180) · `ranking.py` · `codes` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L3)
- [Case prompt](../../../oss/data/cases.jsonl#L3) · [Answer key](../../../oss/data/answers.jsonl#L3)

---

[← q34-one-pass-genrec-interests](q34-one-pass-genrec-interests.md) · [All cases](../../README.md) · [oss-q005 →](oss-q005.md)

# Estimate the correction for a bilateral exchange

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Tabular models · `diagnosis.tabular.probe-f04ce3`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each row has eight pairs of related numerical fields. Predict a calibrated scalar response. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic tabular information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

A tied pair encoder drops the distinction between counterparties. Swapping the two fields preserves their average. Encode the signed difference. Compare the `roles` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **C** and locked the `roles` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch b · Integer bucketing destroys within-bin variation. |
| B | Branch e · A categorical hash conflates distinct sectors. |
| C | Branch c · A tied pair encoder drops the distinction between counterparties. |
| D | Branch d · A missing primary field suppresses the companion value. |
| E | Branch f · The log transform discards the sign of the balance. |
| F | Branch g · Share normalization discards total throughput. |
| G | Branch a · Top coding merges distinct high-valued accounts. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.83893 · 1.37952 · 1.39792
- Seed 331 · 1.60064 · 1.46557 · 1.44883

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L36) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.2004 | 256/256 |
| `resolution` | 1.20098 | 256/256 |
| `scale` | 1.21167 | 256/256 |
| `range` | 1.20026 | 256/256 |
| `categories` | 1.1984 | 256/256 |
| `roles` | 0.507826 | 0/256 |
| `missing` | 1.20257 | 256/256 |
| `balance` | 1.20225 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.20519 · 1.19562 | 1.2004 | 1.19204 · 1.18618 · 1.18444 | 1.18756 |
| **Repair** ✓ | 481 | 0.509375 · 0.506278 | 0.507826 | 0.506319 · 0.506739 · 0.537949 | 0.517002 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.692578 on validation and +0.670553 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.618205, +0.722901]. The required gains were 0.012004 and 0.0118756, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.18783 and the selection averaged 0.508398. Signed gain was +0.679433 with a 95% paired interval of [+0.646729, +0.712136]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.tabular.probe-f04ce3 .grove/probe-f04ce3-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L36) · [Held-out scores](../../../results/research-refits.jsonl#L36) · [Replication](../../../results/research-replication.jsonl#L36) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

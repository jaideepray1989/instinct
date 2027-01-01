# Estimate a settlement residual from a compact record

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Tabular models · `diagnosis.tabular.probe-679ea7`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each row has eight pairs of related numerical fields. Predict a calibrated scalar response. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic tabular information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Integer bucketing destroys within-bin variation. A residual on either side of the bin center rounds to the same value. Keep fractional inputs. Compare the `resolution` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **A** and locked the `resolution` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch b · Integer bucketing destroys within-bin variation. |
| B | Branch g · Share normalization discards total throughput. |
| C | Branch a · Top coding merges distinct high-valued accounts. |
| D | Branch f · The log transform discards the sign of the balance. |
| E | Branch c · A tied pair encoder drops the distinction between counterparties. |
| F | Branch e · A categorical hash conflates distinct sectors. |
| G | Branch d · A missing primary field suppresses the companion value. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.83283 · 1.36675 · 1.44982
- Seed 331 · 1.38328 · 1.34223 · 1.39692

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L33) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.17585 | 256/256 |
| `roles` | 1.18036 | 256/256 |
| `resolution` | 0.89801 | 0/256 |
| `categories` | 1.1784 | 256/256 |
| `scale` | 1.17775 | 256/256 |
| `balance` | 1.18077 | 256/256 |
| `missing` | 1.17822 | 256/256 |
| `range` | 1.1771 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.1762 · 1.17549 | 1.17585 | 1.1955 · 1.1839 · 1.18736 | 1.18892 |
| **Repair** ✓ | 481 | 0.911236 · 0.884784 | 0.89801 | 0.820466 · 0.858613 · 0.907848 | 0.862309 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.277836 on validation and +0.326609 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.207932, +0.445286]. The required gains were 0.0117585 and 0.0118892, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.19831 and the selection averaged 0.888199. Signed gain was +0.310109 with a 95% paired interval of [+0.247037, +0.373182]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.tabular.probe-679ea7 .grove/probe-679ea7-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L33) · [Held-out scores](../../../results/research-refits.jsonl#L33) · [Replication](../../../results/research-replication.jsonl#L33) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

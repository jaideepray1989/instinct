# Estimate a settlement residual from a compact record

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Tabular models · `diagnosis.tabular.probe-679ea7`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each row has eight pairs of related numerical fields. Predict a calibrated scalar response. Each example has a shuffled twin with a different target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic tabular information-loss experiment with paired interventions and a fixed-size neural readout.

**Evaluation** · Independent draws of shuffled pairs under the same intervention, with fresh nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Integer bucketing destroys within-bin variation. A residual on either side of the bin center rounds to the same value. Keep fractional inputs. Compare the `resolution` adapter with the same head and optimizer. The other adapters preserve the colliding representations.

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

- Seed 209 · 0.945762 · 1.00711 · 0.990263
- Seed 331 · 0.952036 · 0.950932 · 1.04835

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L33) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.00524 | 256/256 |
| `roles` | 1.00633 | 256/256 |
| `resolution` | 0.578754 | 0/256 |
| `categories` | 1.00567 | 256/256 |
| `scale` | 1.00666 | 256/256 |
| `balance` | 1.00593 | 256/256 |
| `missing` | 1.00585 | 256/256 |
| `range` | 1.00605 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.00423 · 1.00626 | 1.00524 | 1.02713 · 1.02775 · 1.02374 | 1.02621 |
| **Repair** ✓ | 481 | 0.582012 · 0.575496 | 0.578754 | 0.590465 · 0.589989 · 0.596027 | 0.592161 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.426491 on validation and +0.434048 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.420358, +0.447737]. The required gains were 0.0100524 and 0.0102621, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.01796 and the selection averaged 0.569474. Signed gain was +0.448486 with a 95% paired interval of [+0.425387, +0.471584]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.tabular.probe-679ea7 .grove/probe-679ea7-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L33) · [Held-out scores](../../../results/research-refits.jsonl#L33) · [Replication](../../../results/research-replication.jsonl#L33) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

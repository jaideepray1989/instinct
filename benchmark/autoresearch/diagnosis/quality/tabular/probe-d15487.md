# Estimate a sector-dependent demand adjustment

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Tabular models · `diagnosis.tabular.probe-d15487`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each row has eight pairs of related numerical fields. Predict a calibrated scalar response. Each example has a shuffled twin with a different target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic tabular information-loss experiment with paired interventions and a fixed-size neural readout.

**Evaluation** · Independent draws of shuffled pairs under the same intervention, with fresh nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

A categorical hash conflates distinct sectors. Odd group IDs collide in a two-bin hash. Represent the original sector codes. Compare the `categories` adapter with the same head and optimizer. The other adapters preserve the colliding representations.

The operator supplied the known diagnosis **B** and locked the `categories` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch d · A missing primary field suppresses the companion value. |
| B | Branch e · A categorical hash conflates distinct sectors. |
| C | Branch a · Top coding merges distinct high-valued accounts. |
| D | Branch g · Share normalization discards total throughput. |
| E | Branch c · A tied pair encoder drops the distinction between counterparties. |
| F | Branch b · Integer bucketing destroys within-bin variation. |
| G | Branch f · The log transform discards the sign of the balance. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.03335 · 1.0412 · 1.02389
- Seed 331 · 1.00131 · 1.02509 · 1.08888

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L35) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.02487 | 256/256 |
| `roles` | 1.02561 | 256/256 |
| `scale` | 1.02502 | 256/256 |
| `range` | 1.02521 | 256/256 |
| `resolution` | 1.0249 | 256/256 |
| `missing` | 1.02626 | 256/256 |
| `balance` | 1.02591 | 256/256 |
| `categories` | 0.0415107 | 0/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.02453 · 1.0252 | 1.02487 | 1.02075 · 1.02251 · 1.02037 | 1.02121 |
| **Repair** ✓ | 481 | 0.0425312 · 0.0404901 | 0.0415107 | 0.0419916 · 0.0357719 · 0.0452136 | 0.0409924 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.983357 on validation and +0.980219 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.965499, +0.994938]. The required gains were 0.0102487 and 0.0102121, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.02416 and the selection averaged 0.0380858. Signed gain was +0.986079 with a 95% paired interval of [+0.977582, +0.994575]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.tabular.probe-d15487 .grove/probe-d15487-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L35) · [Held-out scores](../../../results/research-refits.jsonl#L35) · [Replication](../../../results/research-replication.jsonl#L35) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

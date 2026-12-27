# Estimate a ledger adjustment for exceptional activity

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Tabular models · `diagnosis.tabular.probe-1529ad`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each row has eight pairs of related numerical fields. Predict a calibrated scalar response. Each example has a shuffled twin with a different target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic tabular information-loss experiment with paired interventions and a fixed-size neural readout.

**Evaluation** · Independent draws of shuffled pairs under the same intervention, with fresh nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Top coding merges distinct high-valued accounts. Both charges exceed the upper clipping bound. Keep an unclipped high-range path. Compare the `range` adapter with the same head and optimizer. The other adapters preserve the colliding representations.

The operator supplied the known diagnosis **E** and locked the `range` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch g · Share normalization discards total throughput. |
| B | Branch d · A missing primary field suppresses the companion value. |
| C | Branch c · A tied pair encoder drops the distinction between counterparties. |
| D | Branch b · Integer bucketing destroys within-bin variation. |
| E | Branch a · Top coding merges distinct high-valued accounts. |
| F | Branch e · A categorical hash conflates distinct sectors. |
| G | Branch f · The log transform discards the sign of the balance. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.07826 · 0.991078 · 1.09042
- Seed 331 · 1.0706 · 0.970968 · 1.00899

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L32) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.02626 | 256/256 |
| `range` | 0.0473221 | 0/256 |
| `categories` | 1.02948 | 256/256 |
| `roles` | 1.02589 | 256/256 |
| `scale` | 1.0251 | 256/256 |
| `balance` | 1.02572 | 256/256 |
| `resolution` | 1.02609 | 256/256 |
| `missing` | 1.0262 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.02529 · 1.02722 | 1.02626 | 1.02546 · 1.02493 · 1.02595 | 1.02544 |
| **Repair** ✓ | 481 | 0.0464478 · 0.0481964 | 0.0473221 | 0.0438548 · 0.0422813 · 0.0436976 | 0.0432779 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.978933 on validation and +0.982165 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.98086, +0.983471]. The required gains were 0.0102626 and 0.0102544, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.02152 and the selection averaged 0.0459923. Signed gain was +0.975526 with a 95% paired interval of [+0.95227, +0.998781]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.tabular.probe-1529ad .grove/probe-1529ad-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L32) · [Held-out scores](../../../results/research-refits.jsonl#L32) · [Replication](../../../results/research-replication.jsonl#L32) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

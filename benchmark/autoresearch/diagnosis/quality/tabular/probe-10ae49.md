# Estimate a reconciliation correction

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Tabular models · `diagnosis.tabular.probe-10ae49`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each row has eight pairs of related numerical fields. Predict a calibrated scalar response. Each example has a shuffled twin with a different target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic tabular information-loss experiment with paired interventions and a fixed-size neural readout.

**Evaluation** · Independent draws of shuffled pairs under the same intervention, with fresh nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The log transform discards the sign of the balance. Equal positive and negative balances have matching log magnitudes. Preserve signed balances. Compare the `balance` adapter with the same head and optimizer. The other adapters preserve the colliding representations.

The operator supplied the known diagnosis **G** and locked the `balance` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch b · Integer bucketing destroys within-bin variation. |
| B | Branch d · A missing primary field suppresses the companion value. |
| C | Branch c · A tied pair encoder drops the distinction between counterparties. |
| D | Branch g · Share normalization discards total throughput. |
| E | Branch a · Top coding merges distinct high-valued accounts. |
| F | Branch e · A categorical hash conflates distinct sectors. |
| G | Branch f · The log transform discards the sign of the balance. |

Starter training loss at the first, middle and last updates

- Seed 209 · 0.94093 · 1.01051 · 1.08894
- Seed 331 · 1.01169 · 1.12889 · 1.06863

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L31) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.01073 | 256/256 |
| `scale` | 1.01154 | 256/256 |
| `categories` | 1.01237 | 256/256 |
| `missing` | 1.01285 | 256/256 |
| `roles` | 1.01408 | 256/256 |
| `range` | 1.01058 | 256/256 |
| `balance` | 0.173382 | 0/256 |
| `resolution` | 1.0107 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.01153 · 1.00993 | 1.01073 | 1.01904 · 1.02204 · 1.01877 | 1.01995 |
| **Repair** ✓ | 481 | 0.173977 · 0.172786 | 0.173382 | 0.189697 · 0.194861 · 0.182559 | 0.189039 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.837352 on validation and +0.830913 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.819195, +0.84263]. The required gains were 0.0101073 and 0.0101995, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.01044 and the selection averaged 0.1782. Signed gain was +0.832237 with a 95% paired interval of [+0.804133, +0.860341]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.tabular.probe-10ae49 .grove/probe-10ae49-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L31) · [Held-out scores](../../../results/research-refits.jsonl#L31) · [Replication](../../../results/research-replication.jsonl#L31) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

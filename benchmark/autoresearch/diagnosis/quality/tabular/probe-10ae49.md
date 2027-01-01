# Estimate a reconciliation correction

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Tabular models · `diagnosis.tabular.probe-10ae49`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each row has eight pairs of related numerical fields. Predict a calibrated scalar response. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic tabular information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The log transform discards the sign of the balance. Equal positive and negative balances have matching log magnitudes. Preserve signed balances. Compare the `balance` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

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

- Seed 209 · 1.80701 · 1.38405 · 1.37384
- Seed 331 · 1.51523 · 1.37006 · 1.39825

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L31) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.18266 | 256/256 |
| `scale` | 1.1878 | 256/256 |
| `categories` | 1.18283 | 256/256 |
| `missing` | 1.18359 | 256/256 |
| `roles` | 1.18148 | 256/256 |
| `range` | 1.18315 | 256/256 |
| `balance` | 0.538932 | 0/256 |
| `resolution` | 1.1823 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.18241 · 1.18292 | 1.18266 | 1.17914 · 1.18146 · 1.17955 | 1.18005 |
| **Repair** ✓ | 481 | 0.54341 · 0.534454 | 0.538932 | 0.56025 · 0.560915 · 0.57164 | 0.564268 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.64373 on validation and +0.615781 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.598732, +0.63283]. The required gains were 0.0118266 and 0.0118005, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.17785 and the selection averaged 0.573789. Signed gain was +0.604063 with a 95% paired interval of [+0.57688, +0.631246]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.tabular.probe-10ae49 .grove/probe-10ae49-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L31) · [Held-out scores](../../../results/research-refits.jsonl#L31) · [Replication](../../../results/research-replication.jsonl#L31) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

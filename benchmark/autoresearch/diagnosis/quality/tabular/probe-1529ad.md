# Estimate a ledger adjustment for exceptional activity

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Tabular models · `diagnosis.tabular.probe-1529ad`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each row has eight pairs of related numerical fields. Predict a calibrated scalar response. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic tabular information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Top coding merges distinct high-valued accounts. Both charges exceed the upper clipping bound. Keep an unclipped high-range path. Compare the `range` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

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

- Seed 209 · 1.5971 · 1.45486 · 1.39246
- Seed 331 · 1.48346 · 1.42248 · 1.4003

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L32) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.18602 | 256/256 |
| `range` | 0.507317 | 0/256 |
| `categories` | 1.19336 | 256/256 |
| `roles` | 1.19441 | 256/256 |
| `scale` | 1.19659 | 256/256 |
| `balance` | 1.18434 | 256/256 |
| `resolution` | 1.18621 | 256/256 |
| `missing` | 1.1834 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.18426 · 1.18778 | 1.18602 | 1.19451 · 1.17517 · 1.18276 | 1.18414 |
| **Repair** ✓ | 481 | 0.495246 · 0.519388 | 0.507317 | 0.529933 · 0.553767 · 0.530426 | 0.538042 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.678707 on validation and +0.646103 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.590836, +0.70137]. The required gains were 0.0118602 and 0.0118414, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.19522 and the selection averaged 0.515678. Signed gain was +0.679543 with a 95% paired interval of [+0.623926, +0.735161]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.tabular.probe-1529ad .grove/probe-1529ad-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L32) · [Held-out scores](../../../results/research-refits.jsonl#L32) · [Replication](../../../results/research-replication.jsonl#L32) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

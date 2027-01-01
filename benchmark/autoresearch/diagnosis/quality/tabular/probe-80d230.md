# Estimate a service adjustment from an intake form

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Tabular models · `diagnosis.tabular.probe-80d230`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each row has eight pairs of related numerical fields. Predict a calibrated scalar response. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic tabular information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

A missing primary field suppresses the companion value. The gate is zero for both records. Preserve the observed companion even when the primary is absent. Compare the `missing` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **D** and locked the `missing` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch g · Share normalization discards total throughput. |
| B | Branch a · Top coding merges distinct high-valued accounts. |
| C | Branch e · A categorical hash conflates distinct sectors. |
| D | Branch d · A missing primary field suppresses the companion value. |
| E | Branch b · Integer bucketing destroys within-bin variation. |
| F | Branch f · The log transform discards the sign of the balance. |
| G | Branch c · A tied pair encoder drops the distinction between counterparties. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.70988 · 1.42112 · 1.47169
- Seed 331 · 1.60694 · 1.45823 · 1.37761

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L34) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.18941 | 256/256 |
| `scale` | 1.18225 | 256/256 |
| `resolution` | 1.18917 | 256/256 |
| `missing` | 0.484563 | 0/256 |
| `roles` | 1.18701 | 256/256 |
| `balance` | 1.18908 | 256/256 |
| `range` | 1.17935 | 256/256 |
| `categories` | 1.18098 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.17971 · 1.19911 | 1.18941 | 1.17783 · 1.17938 · 1.18251 | 1.17991 |
| **Repair** ✓ | 481 | 0.488187 · 0.48094 | 0.484563 | 0.484528 · 0.482843 · 0.484786 | 0.484052 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.704842 on validation and +0.695856 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.69017, +0.701542]. The required gains were 0.0118941 and 0.0117991, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.19119 and the selection averaged 0.467639. Signed gain was +0.723552 with a 95% paired interval of [+0.692582, +0.754523]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.tabular.probe-80d230 .grove/probe-80d230-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L34) · [Held-out scores](../../../results/research-refits.jsonl#L34) · [Replication](../../../results/research-replication.jsonl#L34) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

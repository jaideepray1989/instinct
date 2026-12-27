# Estimate a reactor's temperature correction

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Time series · `diagnosis.temporal.probe-36cb30`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input has eight time steps and eight simultaneous sensor channels. Predict a calibrated scalar response. Each example has a shuffled twin with a different target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic temporal information-loss experiment with paired interventions and a fixed-size neural readout.

**Evaluation** · Independent draws of shuffled pairs under the same intervention, with fresh nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

A difference filter discards the operating point. A common offset cancels in the endpoint difference. Restore a low frequency path through the time average. Compare the `level` adapter with the same head and optimizer. The other adapters preserve the colliding representations.

The operator supplied the known diagnosis **F** and locked the `level` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch a · Energy pooling removes oscillator phase. |
| B | Branch b · The feeder sampler aliases two switch schedules. |
| C | Branch e · Temporal averaging conflates rising and falling ramps. |
| D | Branch d · The command window truncates the initial pulse. |
| E | Branch f · The lower envelope discards positive transients. |
| F | Branch c · A difference filter discards the operating point. |
| G | Branch g · Independent channel means lose synchronized polarity. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.25536 · 1.03882 · 1.02799
- Seed 331 · 1.04315 · 1.08186 · 0.995197

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L39) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.01106 | 256/256 |
| `sampling` | 1.01184 | 256/256 |
| `peaks` | 1.0121 | 256/256 |
| `coupling` | 1.01165 | 256/256 |
| `direction` | 1.01144 | 256/256 |
| `phase` | 1.01215 | 256/256 |
| `level` | 0.189416 | 0/256 |
| `memory` | 1.01295 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.01083 · 1.01128 | 1.01106 | 1.02516 · 1.02447 · 1.02308 | 1.02424 |
| **Repair** ✓ | 481 | 0.190488 · 0.188345 | 0.189416 | 0.178523 · 0.178948 · 0.178034 | 0.178502 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.821641 on validation and +0.845733 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.843713, +0.847754]. The required gains were 0.0101106 and 0.0102424, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.01163 and the selection averaged 0.177218. Signed gain was +0.834408 with a 95% paired interval of [+0.82924, +0.839576]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.temporal.probe-36cb30 .grove/probe-36cb30-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L39) · [Held-out scores](../../../results/research-refits.jsonl#L39) · [Replication](../../../results/research-replication.jsonl#L39) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

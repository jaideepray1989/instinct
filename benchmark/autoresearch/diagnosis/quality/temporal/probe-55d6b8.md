# Predict torque correction for coupled drive signals

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Time series · `diagnosis.temporal.probe-55d6b8`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input has eight time steps and eight simultaneous sensor channels. Predict a calibrated scalar response. Each example has a shuffled twin with a different target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic temporal information-loss experiment with paired interventions and a fixed-size neural readout.

**Evaluation** · Independent draws of shuffled pairs under the same intervention, with fresh nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Independent channel means lose synchronized polarity. A channel can reverse without changing its mean. Pool aligned products with the reference waveform. Compare the `coupling` adapter with the same head and optimizer. The other adapters preserve the colliding representations.

The operator supplied the known diagnosis **E** and locked the `coupling` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch c · A difference filter discards the operating point. |
| B | Branch d · The command window truncates the initial pulse. |
| C | Branch e · Temporal averaging conflates rising and falling ramps. |
| D | Branch f · The lower envelope discards positive transients. |
| E | Branch g · Independent channel means lose synchronized polarity. |
| F | Branch a · Energy pooling removes oscillator phase. |
| G | Branch b · The feeder sampler aliases two switch schedules. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.20477 · 1.03716 · 1.00601
- Seed 331 · 1.0097 · 1.04142 · 0.984418

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L40) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.01848 | 256/256 |
| `coupling` | 0.0436361 | 0/256 |
| `memory` | 1.01911 | 256/256 |
| `phase` | 1.01891 | 256/256 |
| `peaks` | 1.01937 | 256/256 |
| `sampling` | 1.01878 | 256/256 |
| `level` | 1.01896 | 256/256 |
| `direction` | 1.01838 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.01875 · 1.01821 | 1.01848 | 1.02766 · 1.02644 · 1.02651 | 1.02687 |
| **Repair** ✓ | 481 | 0.0418102 · 0.0454619 | 0.0436361 | 0.0377314 · 0.0400757 · 0.0354139 | 0.0377403 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.974843 on validation and +0.989129 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.983004, +0.995255]. The required gains were 0.0101848 and 0.0102687, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.02072 and the selection averaged 0.042656. Signed gain was +0.978062 with a 95% paired interval of [+0.974365, +0.98176]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.temporal.probe-55d6b8 .grove/probe-55d6b8-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L40) · [Held-out scores](../../../results/research-refits.jsonl#L40) · [Replication](../../../results/research-replication.jsonl#L40) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

# Estimate relay stress from a transient trace

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Time series · `diagnosis.temporal.probe-d3f408`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input has eight time steps and eight simultaneous sensor channels. Predict a calibrated scalar response. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic temporal information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 160 AdamW steps at learning rate 0.02, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The lower envelope discards positive transients. Both traces have a zero minimum. Track the upper envelope instead. Compare the `peaks` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **G** and locked the `peaks` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch e · Temporal averaging conflates rising and falling ramps. |
| B | Branch d · The command window truncates the initial pulse. |
| C | Branch g · Independent channel means lose synchronized polarity. |
| D | Branch b · The feeder sampler aliases two switch schedules. |
| E | Branch a · Energy pooling removes oscillator phase. |
| F | Branch c · A difference filter discards the operating point. |
| G | Branch f · The lower envelope discards positive transients. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.70838 · 1.57111 · 1.63663
- Seed 331 · 1.77828 · 1.61055 · 1.65326

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L42) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.25109 | 256/256 |
| `coupling` | 1.25595 | 256/256 |
| `peaks` | 0.484945 | 0/256 |
| `memory` | 1.25356 | 256/256 |
| `phase` | 1.25296 | 256/256 |
| `level` | 1.25347 | 256/256 |
| `sampling` | 1.25612 | 256/256 |
| `direction` | 1.25499 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.25203 · 1.25015 | 1.25109 | 1.257 · 1.25346 · 1.25668 | 1.25572 |
| **Repair** ✓ | 481 | 0.447139 · 0.522752 | 0.484945 | 0.501978 · 0.484516 · 0.494655 | 0.493717 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.766141 on validation and +0.762 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.744709, +0.779292]. The required gains were 0.0125109 and 0.0125572, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.2845 and the selection averaged 0.480053. Signed gain was +0.804448 with a 95% paired interval of [+0.728826, +0.88007]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.temporal.probe-d3f408 .grove/probe-d3f408-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L42) · [Held-out scores](../../../results/research-refits.jsonl#L42) · [Replication](../../../results/research-replication.jsonl#L42) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

# Estimate the correction applied by a servo

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Time series · `diagnosis.temporal.probe-19c768`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input has eight time steps and eight simultaneous sensor channels. Predict a calibrated scalar response. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic temporal information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 160 AdamW steps at learning rate 0.02, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Energy pooling removes oscillator phase. Inverting a periodic waveform preserves its squared energy. Retain an initial signed sample. Compare the `phase` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **A** and locked the `phase` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch a · Energy pooling removes oscillator phase. |
| B | Branch c · A difference filter discards the operating point. |
| C | Branch f · The lower envelope discards positive transients. |
| D | Branch b · The feeder sampler aliases two switch schedules. |
| E | Branch g · Independent channel means lose synchronized polarity. |
| F | Branch d · The command window truncates the initial pulse. |
| G | Branch e · Temporal averaging conflates rising and falling ramps. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.68773 · 1.6051 · 1.66715
- Seed 331 · 1.96795 · 1.71579 · 1.55199

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L38) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.27201 | 256/256 |
| `level` | 1.27349 | 256/256 |
| `direction` | 1.26978 | 256/256 |
| `phase` | 0.458814 | 0/256 |
| `peaks` | 1.26675 | 256/256 |
| `sampling` | 1.27404 | 256/256 |
| `coupling` | 1.27411 | 256/256 |
| `memory` | 1.27328 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.2823 · 1.26172 | 1.27201 | 1.26575 · 1.26447 · 1.25881 | 1.26301 |
| **Repair** ✓ | 481 | 0.452316 · 0.465312 | 0.458814 | 0.453149 · 0.457118 · 0.456387 | 0.455551 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.813198 on validation and +0.80746 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.794812, +0.820108]. The required gains were 0.0127201 and 0.0126301, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.25941 and the selection averaged 0.442566. Signed gain was +0.816848 with a 95% paired interval of [+0.786157, +0.847539]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.temporal.probe-19c768 .grove/probe-19c768-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L38) · [Held-out scores](../../../results/research-refits.jsonl#L38) · [Replication](../../../results/research-replication.jsonl#L38) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

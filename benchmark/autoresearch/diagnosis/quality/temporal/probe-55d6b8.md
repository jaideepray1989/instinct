# Predict torque correction for coupled drive signals

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Time series · `diagnosis.temporal.probe-55d6b8`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input has eight time steps and eight simultaneous sensor channels. Predict a calibrated scalar response. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic temporal information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 160 AdamW steps at learning rate 0.02, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Independent channel means lose synchronized polarity. A channel can reverse without changing its mean. Pool aligned products with the reference waveform. Compare the `coupling` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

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

- Seed 209 · 1.62444 · 1.6607 · 1.58725
- Seed 331 · 1.84341 · 1.6223 · 1.67189

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L40) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.28563 | 256/256 |
| `coupling` | 0.435386 | 0/256 |
| `memory` | 1.28513 | 256/256 |
| `phase` | 1.2871 | 256/256 |
| `peaks` | 1.28529 | 256/256 |
| `sampling` | 1.28713 | 256/256 |
| `level` | 1.28579 | 256/256 |
| `direction` | 1.29343 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.27973 · 1.29154 | 1.28563 | 1.26071 · 1.26044 · 1.26656 | 1.26257 |
| **Repair** ✓ | 481 | 0.427972 · 0.4428 | 0.435386 | 0.486164 · 0.460517 · 0.461909 | 0.46953 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.850248 on validation and +0.793041 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.752812, +0.833269]. The required gains were 0.0128563 and 0.0126257, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.26731 and the selection averaged 0.443884. Signed gain was +0.823428 with a 95% paired interval of [+0.809655, +0.837202]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.temporal.probe-55d6b8 .grove/probe-55d6b8-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L40) · [Held-out scores](../../../results/research-refits.jsonl#L40) · [Replication](../../../results/research-replication.jsonl#L40) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

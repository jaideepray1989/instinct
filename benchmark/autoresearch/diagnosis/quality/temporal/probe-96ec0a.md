# Estimate the delayed response of a control arm

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Time series · `diagnosis.temporal.probe-96ec0a`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input has eight time steps and eight simultaneous sensor channels. Predict a calibrated scalar response. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic temporal information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 160 AdamW steps at learning rate 0.02, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The command window truncates the initial pulse. Only the start of the trace changes. Give the readout a receptive field reaching the first command. Compare the `memory` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **B** and locked the `memory` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch e · Temporal averaging conflates rising and falling ramps. |
| B | Branch d · The command window truncates the initial pulse. |
| C | Branch b · The feeder sampler aliases two switch schedules. |
| D | Branch a · Energy pooling removes oscillator phase. |
| E | Branch g · Independent channel means lose synchronized polarity. |
| F | Branch f · The lower envelope discards positive transients. |
| G | Branch c · A difference filter discards the operating point. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.71824 · 1.62221 · 1.54391
- Seed 331 · 1.75225 · 1.60157 · 1.71971

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L41) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.25672 | 256/256 |
| `phase` | 1.25215 | 256/256 |
| `sampling` | 1.257 | 256/256 |
| `direction` | 1.2605 | 256/256 |
| `peaks` | 1.25016 | 256/256 |
| `level` | 1.25141 | 256/256 |
| `coupling` | 1.25877 | 256/256 |
| `memory` | 0.48574 | 0/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.25478 · 1.25866 | 1.25672 | 1.27904 · 1.26918 · 1.26557 | 1.27126 |
| **Repair** ✓ | 481 | 0.473312 · 0.498168 | 0.48574 | 0.481632 · 0.469502 · 0.499246 | 0.48346 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.770984 on validation and +0.787803 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.741517, +0.83409]. The required gains were 0.0125672 and 0.0127126, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.27835 and the selection averaged 0.471807. Signed gain was +0.806546 with a 95% paired interval of [+0.737096, +0.875997]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.temporal.probe-96ec0a .grove/probe-96ec0a-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L41) · [Held-out scores](../../../results/research-refits.jsonl#L41) · [Replication](../../../results/research-replication.jsonl#L41) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

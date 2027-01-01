# Predict the controller action for a changing demand

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Time series · `diagnosis.temporal.probe-15282b`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input has eight time steps and eight simultaneous sensor channels. Predict a calibrated scalar response. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic temporal information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 160 AdamW steps at learning rate 0.02, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Temporal averaging conflates rising and falling ramps. A ramp and its reversal have the same integral. Add a signed endpoint difference. Compare the `direction` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **D** and locked the `direction` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch d · The command window truncates the initial pulse. |
| B | Branch b · The feeder sampler aliases two switch schedules. |
| C | Branch c · A difference filter discards the operating point. |
| D | Branch e · Temporal averaging conflates rising and falling ramps. |
| E | Branch a · Energy pooling removes oscillator phase. |
| F | Branch g · Independent channel means lose synchronized polarity. |
| G | Branch f · The lower envelope discards positive transients. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.93286 · 1.77096 · 1.67047
- Seed 331 · 1.77259 · 1.67054 · 1.54622

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L37) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.25471 | 256/256 |
| `coupling` | 1.25971 | 256/256 |
| `memory` | 1.25863 | 256/256 |
| `peaks` | 1.25941 | 256/256 |
| `level` | 1.25551 | 256/256 |
| `direction` | 0.459721 | 0/256 |
| `phase` | 1.25413 | 256/256 |
| `sampling` | 1.2561 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.25554 · 1.25388 | 1.25471 | 1.26123 · 1.26652 · 1.27604 | 1.26793 |
| **Repair** ✓ | 481 | 0.452174 · 0.467268 | 0.459721 | 0.461731 · 0.444579 · 0.454526 | 0.453612 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.79499 on validation and +0.814317 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.782431, +0.846204]. The required gains were 0.0125471 and 0.0126793, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.2714 and the selection averaged 0.460068. Signed gain was +0.811336 with a 95% paired interval of [+0.748451, +0.874222]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.temporal.probe-15282b .grove/probe-15282b-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L37) · [Held-out scores](../../../results/research-refits.jsonl#L37) · [Replication](../../../results/research-replication.jsonl#L37) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

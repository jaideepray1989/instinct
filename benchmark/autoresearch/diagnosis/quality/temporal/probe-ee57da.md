# Predict the load adjustment of a switched feeder

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Time series · `diagnosis.temporal.probe-ee57da`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input has eight time steps and eight simultaneous sensor channels. Predict a calibrated scalar response. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic temporal information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 160 AdamW steps at learning rate 0.02, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The feeder sampler aliases two switch schedules. The even samples are identical. Include the interleaved switch state. Compare the `sampling` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **C** and locked the `sampling` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch a · Energy pooling removes oscillator phase. |
| B | Branch e · Temporal averaging conflates rising and falling ramps. |
| C | Branch b · The feeder sampler aliases two switch schedules. |
| D | Branch g · Independent channel means lose synchronized polarity. |
| E | Branch d · The command window truncates the initial pulse. |
| F | Branch f · The lower envelope discards positive transients. |
| G | Branch c · A difference filter discards the operating point. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.60397 · 1.49739 · 1.62336
- Seed 331 · 1.86935 · 1.71509 · 1.54525

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L43) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.25738 | 256/256 |
| `phase` | 1.25992 | 256/256 |
| `peaks` | 1.2631 | 256/256 |
| `coupling` | 1.26242 | 256/256 |
| `sampling` | 0.455997 | 0/256 |
| `memory` | 1.25744 | 256/256 |
| `level` | 1.25441 | 256/256 |
| `direction` | 1.26489 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.25716 · 1.25761 | 1.25738 | 1.26231 · 1.27299 · 1.26844 | 1.26791 |
| **Repair** ✓ | 481 | 0.450987 · 0.461006 | 0.455997 | 0.448252 · 0.49702 · 0.444895 | 0.463389 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.801387 on validation and +0.804525 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.741982, +0.867068]. The required gains were 0.0125738 and 0.0126791, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.26967 and the selection averaged 0.451405. Signed gain was +0.818264 with a 95% paired interval of [+0.780734, +0.855795]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.temporal.probe-ee57da .grove/probe-ee57da-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L43) · [Held-out scores](../../../results/research-refits.jsonl#L43) · [Replication](../../../results/research-replication.jsonl#L43) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

# Predict the load adjustment of a switched feeder

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Time series · `diagnosis.temporal.probe-ee57da`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input has eight time steps and eight simultaneous sensor channels. Predict a calibrated scalar response. Each example has a shuffled twin with a different target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic temporal information-loss experiment with paired interventions and a fixed-size neural readout.

**Evaluation** · Independent draws of shuffled pairs under the same intervention, with fresh nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The feeder sampler aliases two switch schedules. The even samples are identical. Include the interleaved switch state. Compare the `sampling` adapter with the same head and optimizer. The other adapters preserve the colliding representations.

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

- Seed 209 · 1.04465 · 0.985848 · 0.970163
- Seed 331 · 1.13494 · 1.0456 · 1.01995

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L43) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.02613 | 256/256 |
| `phase` | 1.02697 | 256/256 |
| `peaks` | 1.02689 | 256/256 |
| `coupling` | 1.02724 | 256/256 |
| `sampling` | 0.04127 | 0/256 |
| `memory` | 1.02658 | 256/256 |
| `level` | 1.02726 | 256/256 |
| `direction` | 1.02616 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.02601 · 1.02625 | 1.02613 | 1.02169 · 1.02333 · 1.0237 | 1.02291 |
| **Repair** ✓ | 481 | 0.044893 · 0.0376471 | 0.04127 | 0.0413967 · 0.0374328 · 0.0460884 | 0.0416393 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.984862 on validation and +0.981269 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.970764, +0.991774]. The required gains were 0.0102613 and 0.0102291, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.02285 and the selection averaged 0.039152. Signed gain was +0.983698 with a 95% paired interval of [+0.976942, +0.990454]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.temporal.probe-ee57da .grove/probe-ee57da-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L43) · [Held-out scores](../../../results/research-refits.jsonl#L43) · [Replication](../../../results/research-replication.jsonl#L43) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

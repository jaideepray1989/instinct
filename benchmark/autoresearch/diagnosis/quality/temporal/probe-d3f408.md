# Estimate relay stress from a transient trace

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Time series · `diagnosis.temporal.probe-d3f408`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input has eight time steps and eight simultaneous sensor channels. Predict a calibrated scalar response. Each example has a shuffled twin with a different target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic temporal information-loss experiment with paired interventions and a fixed-size neural readout.

**Evaluation** · Independent draws of shuffled pairs under the same intervention, with fresh nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The lower envelope discards positive transients. Both traces have a zero minimum. Track the upper envelope instead. Compare the `peaks` adapter with the same head and optimizer. The other adapters preserve the colliding representations.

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

- Seed 209 · 0.984921 · 1.11921 · 1.02699
- Seed 331 · 1.05433 · 0.962753 · 1.06843

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L42) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.02936 | 256/256 |
| `coupling` | 1.02998 | 256/256 |
| `peaks` | 0.0371965 | 0/256 |
| `memory` | 1.02988 | 256/256 |
| `phase` | 1.02799 | 256/256 |
| `level` | 1.02851 | 256/256 |
| `sampling` | 1.02989 | 256/256 |
| `direction` | 1.02862 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.02916 · 1.02955 | 1.02936 | 1.01561 · 1.01512 · 1.01684 | 1.01586 |
| **Repair** ✓ | 481 | 0.0370607 · 0.0373323 | 0.0371965 | 0.0343906 · 0.0401982 · 0.0329366 | 0.0358418 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.992159 on validation and +0.980015 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.968563, +0.991467]. The required gains were 0.0102936 and 0.0101586, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.02489 and the selection averaged 0.0321387. Signed gain was +0.992748 with a 95% paired interval of [+0.979628, +1.00587]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.temporal.probe-d3f408 .grove/probe-d3f408-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L42) · [Held-out scores](../../../results/research-refits.jsonl#L42) · [Replication](../../../results/research-replication.jsonl#L42) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

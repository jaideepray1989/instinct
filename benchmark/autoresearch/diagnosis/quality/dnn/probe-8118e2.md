# Recover a correction to an embedding readout

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Neural ranking and ads · `diagnosis.dnn.probe-8118e2`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input contains eight pairs of frozen latent activations. Predict a calibrated scalar response. Each example has a shuffled twin with a different target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic dnn information-loss experiment with paired interventions and a fixed-size neural readout.

**Evaluation** · Independent draws of shuffled pairs under the same intervention, with fresh nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Layer normalization removes a shared offset. Adding a constant to both channels leaves the normalized pair fixed. Provide a pre-normalization skip path. Compare the `shortcut` adapter with the same head and optimizer. The other adapters preserve the colliding representations.

The operator supplied the known diagnosis **C** and locked the `shortcut` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch g · A probability bottleneck hides the common logit level. |
| B | Branch d · A closed multiplicative gate disconnects an expert. |
| C | Branch c · Layer normalization removes a shared offset. |
| D | Branch e · Symmetric fusion of the two towers cancels antisymmetric information. |
| E | Branch b · A high-gain activation saturates in finite precision. |
| F | Branch f · A radial projection loses direction in embedding space. |
| G | Branch a · A rectifier is inactive over the observed input range. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.15138 · 0.968315 · 0.935158
- Seed 331 · 0.962389 · 0.921757 · 1.01532

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L4) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.00668 | 256/256 |
| `kernel` | 1.0082 | 256/256 |
| `bypass` | 1.00701 | 256/256 |
| `untie` | 1.00865 | 256/256 |
| `slope` | 1.00665 | 256/256 |
| `temperature` | 1.00664 | 256/256 |
| `shortcut` | 0.0315068 | 0/256 |
| `logits` | 1.0096 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.00696 · 1.0064 | 1.00668 | 1.01784 · 1.02095 · 1.01689 | 1.01856 |
| **Repair** ✓ | 481 | 0.0317733 · 0.0312404 | 0.0315068 | 0.0305933 · 0.0328488 · 0.0319268 | 0.0317897 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.975174 on validation and +0.986771 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.982741, +0.990801]. The required gains were 0.0100668 and 0.0101856, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.01678 and the selection averaged 0.0326031. Signed gain was +0.984175 with a 95% paired interval of [+0.981632, +0.986719]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.dnn.probe-8118e2 .grove/probe-8118e2-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L4) · [Held-out scores](../../../results/research-refits.jsonl#L4) · [Replication](../../../results/research-replication.jsonl#L4) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

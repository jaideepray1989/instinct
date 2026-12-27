# Predict an adjustment to a confidence estimate

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Neural ranking and ads · `diagnosis.dnn.probe-d3ebf2`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input contains eight pairs of frozen latent activations. Predict a calibrated scalar response. Each example has a shuffled twin with a different target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic dnn information-loss experiment with paired interventions and a fixed-size neural readout.

**Evaluation** · Independent draws of shuffled pairs under the same intervention, with fresh nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

A high-gain activation saturates in finite precision. A hundredfold gain rounds both responses to one after tanh. Lower the gain before activation. Compare the `temperature` adapter with the same head and optimizer. The other adapters preserve the colliding representations.

The operator supplied the known diagnosis **D** and locked the `temperature` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch e · Symmetric fusion of the two towers cancels antisymmetric information. |
| B | Branch g · A probability bottleneck hides the common logit level. |
| C | Branch a · A rectifier is inactive over the observed input range. |
| D | Branch b · A high-gain activation saturates in finite precision. |
| E | Branch f · A radial projection loses direction in embedding space. |
| F | Branch d · A closed multiplicative gate disconnects an expert. |
| G | Branch c · Layer normalization removes a shared offset. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.00228 · 1.02166 · 1.05398
- Seed 331 · 1.09661 · 1.06752 · 1.03587

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L5) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.01673 | 256/256 |
| `kernel` | 1.01818 | 256/256 |
| `slope` | 1.01691 | 256/256 |
| `temperature` | 0.0846413 | 0/256 |
| `shortcut` | 1.0176 | 256/256 |
| `bypass` | 1.01705 | 256/256 |
| `logits` | 1.01718 | 256/256 |
| `untie` | 1.01913 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.0171 · 1.01637 | 1.01673 | 1.02572 · 1.01492 · 1.02534 | 1.02199 |
| **Repair** ✓ | 481 | 0.078467 · 0.0908156 | 0.0846413 | 0.100332 · 0.090336 · 0.0699538 | 0.0868739 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.932091 on validation and +0.935117 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.891499, +0.978735]. The required gains were 0.0101673 and 0.0102199, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.01386 and the selection averaged 0.0805722. Signed gain was +0.93329 with a 95% paired interval of [+0.925875, +0.940706]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.dnn.probe-d3ebf2 .grove/probe-d3ebf2-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L5) · [Held-out scores](../../../results/research-refits.jsonl#L5) · [Replication](../../../results/research-replication.jsonl#L5) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

# Estimate the correction to a prototype score

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Neural ranking and ads · `diagnosis.dnn.probe-e99474`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input contains eight pairs of frozen latent activations. Predict a calibrated scalar response. Each example has a shuffled twin with a different target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic dnn information-loss experiment with paired interventions and a fixed-size neural readout.

**Evaluation** · Independent draws of shuffled pairs under the same intervention, with fresh nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

A radial projection loses direction in embedding space. Reflection preserves the squared radius. Retain a signed coordinate in the projection. Compare the `kernel` adapter with the same head and optimizer. The other adapters preserve the colliding representations.

The operator supplied the known diagnosis **B** and locked the `kernel` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch a · A rectifier is inactive over the observed input range. |
| B | Branch f · A radial projection loses direction in embedding space. |
| C | Branch c · Layer normalization removes a shared offset. |
| D | Branch d · A closed multiplicative gate disconnects an expert. |
| E | Branch b · A high-gain activation saturates in finite precision. |
| F | Branch e · Symmetric fusion of the two towers cancels antisymmetric information. |
| G | Branch g · A probability bottleneck hides the common logit level. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.13257 · 1.05446 · 1.06465
- Seed 331 · 0.944836 · 0.942835 · 1.05097

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L7) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.02866 | 256/256 |
| `kernel` | 0.0318328 | 0/256 |
| `temperature` | 1.02852 | 256/256 |
| `slope` | 1.02909 | 256/256 |
| `bypass` | 1.02899 | 256/256 |
| `shortcut` | 1.02919 | 256/256 |
| `logits` | 1.02873 | 256/256 |
| `untie` | 1.03038 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.02972 · 1.02761 | 1.02866 | 1.02029 · 1.02887 · 1.02181 | 1.02366 |
| **Repair** ✓ | 481 | 0.0321445 · 0.0315212 | 0.0318328 | 0.0365102 · 0.0349608 · 0.0327419 | 0.0347376 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.996832 on validation and +0.988921 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.976323, +1.00152]. The required gains were 0.0102866 and 0.0102366, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.02246 and the selection averaged 0.0322327. Signed gain was +0.99023 with a 95% paired interval of [+0.985024, +0.995436]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.dnn.probe-e99474 .grove/probe-e99474-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L7) · [Held-out scores](../../../results/research-refits.jsonl#L7) · [Replication](../../../results/research-replication.jsonl#L7) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

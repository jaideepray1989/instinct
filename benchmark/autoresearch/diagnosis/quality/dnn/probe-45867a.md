# Predict a comparison from twin latent codes

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Neural ranking and ads · `diagnosis.dnn.probe-45867a`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input contains eight pairs of frozen latent activations. Predict a calibrated scalar response. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic dnn information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Symmetric fusion of the two towers cancels antisymmetric information. Reversing the two codes preserves the sum. Use an ordered combination. Compare the `untie` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **A** and locked the `untie` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch e · Symmetric fusion of the two towers cancels antisymmetric information. |
| B | Branch c · Layer normalization removes a shared offset. |
| C | Branch d · A closed multiplicative gate disconnects an expert. |
| D | Branch f · A radial projection loses direction in embedding space. |
| E | Branch g · A probability bottleneck hides the common logit level. |
| F | Branch b · A high-gain activation saturates in finite precision. |
| G | Branch a · A rectifier is inactive over the observed input range. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.72682 · 1.40355 · 1.38656
- Seed 331 · 1.56299 · 1.3716 · 1.35862

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L2) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.18659 | 256/256 |
| `kernel` | 1.18134 | 256/256 |
| `logits` | 1.18927 | 256/256 |
| `slope` | 1.18662 | 256/256 |
| `bypass` | 1.19301 | 256/256 |
| `untie` | 0.497108 | 0/256 |
| `temperature` | 1.18657 | 256/256 |
| `shortcut` | 1.18925 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.18735 · 1.18582 | 1.18659 | 1.18622 · 1.18129 · 1.18846 | 1.18533 |
| **Repair** ✓ | 481 | 0.500361 · 0.493854 | 0.497108 | 0.480121 · 0.484011 · 0.487712 | 0.483948 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.689481 on validation and +0.701378 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.690336, +0.71242]. The required gains were 0.0118659 and 0.0118533, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.18874 and the selection averaged 0.503135. Signed gain was +0.685602 with a 95% paired interval of [+0.678335, +0.69287]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.dnn.probe-45867a .grove/probe-45867a-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L2) · [Held-out scores](../../../results/research-refits.jsonl#L2) · [Replication](../../../results/research-replication.jsonl#L2) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

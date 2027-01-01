# Estimate the residual of a gated expert

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Neural ranking and ads · `diagnosis.dnn.probe-e61bd6`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input contains eight pairs of frozen latent activations. Predict a calibrated scalar response. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic dnn information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

A closed multiplicative gate disconnects an expert. The gate preactivation is nonpositive throughout the probe. Bypass the gate with an additive path. Compare the `bypass` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **G** and locked the `bypass` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch g · A probability bottleneck hides the common logit level. |
| B | Branch a · A rectifier is inactive over the observed input range. |
| C | Branch f · A radial projection loses direction in embedding space. |
| D | Branch b · A high-gain activation saturates in finite precision. |
| E | Branch c · Layer normalization removes a shared offset. |
| F | Branch e · Symmetric fusion of the two towers cancels antisymmetric information. |
| G | Branch d · A closed multiplicative gate disconnects an expert. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.54721 · 1.52346 · 1.40419
- Seed 331 · 1.61561 · 1.27454 · 1.46409

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L6) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.17915 | 256/256 |
| `kernel` | 1.17852 | 256/256 |
| `untie` | 1.18026 | 256/256 |
| `slope` | 1.17951 | 256/256 |
| `bypass` | 0.45632 | 0/256 |
| `temperature` | 1.17861 | 256/256 |
| `shortcut` | 1.17927 | 256/256 |
| `logits` | 1.18096 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.17908 · 1.17923 | 1.17915 | 1.18085 · 1.18205 · 1.18372 | 1.1822 |
| **Repair** ✓ | 481 | 0.462896 · 0.449744 | 0.45632 | 0.454147 · 0.441998 · 0.433317 | 0.443154 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.722832 on validation and +0.739051 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.709535, +0.768567]. The required gains were 0.0117915 and 0.011822, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.1976 and the selection averaged 0.448019. Signed gain was +0.749584 with a 95% paired interval of [+0.727269, +0.7719]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.dnn.probe-e61bd6 .grove/probe-e61bd6-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L6) · [Held-out scores](../../../results/research-refits.jsonl#L6) · [Replication](../../../results/research-replication.jsonl#L6) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

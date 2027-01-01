# Decode a signed residual from a frozen representation

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Neural ranking and ads · `diagnosis.dnn.probe-244f47`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input contains eight pairs of frozen latent activations. Predict a calibrated scalar response. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic dnn information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

A rectifier is inactive over the observed input range. Both stimulus levels fall below zero. A nonzero negative slope preserves their separation. Compare the `slope` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **E** and locked the `slope` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch e · Symmetric fusion of the two towers cancels antisymmetric information. |
| B | Branch g · A probability bottleneck hides the common logit level. |
| C | Branch f · A radial projection loses direction in embedding space. |
| D | Branch d · A closed multiplicative gate disconnects an expert. |
| E | Branch a · A rectifier is inactive over the observed input range. |
| F | Branch b · A high-gain activation saturates in finite precision. |
| G | Branch c · Layer normalization removes a shared offset. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.76376 · 1.37947 · 1.3582
- Seed 331 · 1.54505 · 1.38992 · 1.44548

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L1) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.19929 | 256/256 |
| `shortcut` | 1.19787 | 256/256 |
| `temperature` | 1.19891 | 256/256 |
| `kernel` | 1.1957 | 256/256 |
| `bypass` | 1.20188 | 256/256 |
| `logits` | 1.19981 | 256/256 |
| `untie` | 1.19987 | 256/256 |
| `slope` | 0.433226 | 0/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.19424 · 1.20433 | 1.19929 | 1.1769 · 1.17218 · 1.172 | 1.17369 |
| **Repair** ✓ | 481 | 0.425711 · 0.440742 | 0.433226 | 0.460963 · 0.449989 · 0.441938 | 0.450963 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.766059 on validation and +0.72273 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.705144, +0.740315]. The required gains were 0.0119929 and 0.0117369, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.18411 and the selection averaged 0.455748. Signed gain was +0.728367 with a 95% paired interval of [+0.663917, +0.792816]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.dnn.probe-244f47 .grove/probe-244f47-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L1) · [Held-out scores](../../../results/research-refits.jsonl#L1) · [Replication](../../../results/research-replication.jsonl#L1) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

# Predict an adjustment to a confidence estimate

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Neural ranking and ads · `diagnosis.dnn.probe-d3ebf2`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input contains eight pairs of frozen latent activations. Predict a calibrated scalar response. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic dnn information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

A high-gain activation saturates in finite precision. A hundredfold gain rounds both responses to one after tanh. Lower the gain before activation. Compare the `temperature` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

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

- Seed 209 · 1.66623 · 1.39632 · 1.36541
- Seed 331 · 1.66211 · 1.49623 · 1.38564

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L5) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.18877 | 256/256 |
| `kernel` | 1.18523 | 256/256 |
| `slope` | 1.18937 | 256/256 |
| `temperature` | 0.85513 | 0/256 |
| `shortcut` | 1.19113 | 256/256 |
| `bypass` | 1.19 | 256/256 |
| `logits` | 1.18921 | 256/256 |
| `untie` | 1.19358 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.19295 · 1.1846 | 1.18877 | 1.18531 · 1.1851 · 1.18835 | 1.18625 |
| **Repair** ✓ | 481 | 0.911862 · 0.798399 | 0.85513 | 0.697579 · 0.866104 · 0.940146 | 0.83461 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.333642 on validation and +0.351644 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.045949, +0.657339]. The required gains were 0.0118877 and 0.0118625, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.18842 and the selection averaged 0.831686. Signed gain was +0.356734 with a 95% paired interval of [-0.0545594, +0.768026]. **Confirmed**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.dnn.probe-d3ebf2 .grove/probe-d3ebf2-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L5) · [Held-out scores](../../../results/research-refits.jsonl#L5) · [Replication](../../../results/research-replication.jsonl#L5) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

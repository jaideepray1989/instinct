# Estimate a calibration term from a frozen network

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Neural ranking and ads · `diagnosis.dnn.probe-4a9f50`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input contains eight pairs of frozen latent activations. Predict a calibrated scalar response. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic dnn information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

A probability bottleneck hides the common logit level. Adding a constant to every logit preserves softmax. Pass through the pre-softmax score. Compare the `logits` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **F** and locked the `logits` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch c · Layer normalization removes a shared offset. |
| B | Branch b · A high-gain activation saturates in finite precision. |
| C | Branch e · Symmetric fusion of the two towers cancels antisymmetric information. |
| D | Branch f · A radial projection loses direction in embedding space. |
| E | Branch a · A rectifier is inactive over the observed input range. |
| F | Branch g · A probability bottleneck hides the common logit level. |
| G | Branch d · A closed multiplicative gate disconnects an expert. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.54114 · 1.39126 · 1.41256
- Seed 331 · 1.44801 · 1.39493 · 1.37581

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L3) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.18391 | 256/256 |
| `temperature` | 1.18425 | 256/256 |
| `logits` | 0.432908 | 0/256 |
| `kernel` | 1.18319 | 256/256 |
| `untie` | 1.1818 | 256/256 |
| `slope` | 1.18309 | 256/256 |
| `shortcut` | 1.18898 | 256/256 |
| `bypass` | 1.18565 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.18029 · 1.18752 | 1.18391 | 1.19771 · 1.19929 · 1.18548 | 1.19416 |
| **Repair** ✓ | 481 | 0.434676 · 0.43114 | 0.432908 | 0.424846 · 0.437916 · 0.438931 | 0.433898 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.750999 on validation and +0.760264 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.727488, +0.79304]. The required gains were 0.0118391 and 0.0119416, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.17915 and the selection averaged 0.448788. Signed gain was +0.730363 with a 95% paired interval of [+0.715867, +0.744859]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.dnn.probe-4a9f50 .grove/probe-4a9f50-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L3) · [Held-out scores](../../../results/research-refits.jsonl#L3) · [Replication](../../../results/research-replication.jsonl#L3) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

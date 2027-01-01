# Recover a correction to an embedding readout

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Neural ranking and ads · `diagnosis.dnn.probe-8118e2`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input contains eight pairs of frozen latent activations. Predict a calibrated scalar response. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic dnn information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Layer normalization removes a shared offset. Adding a constant to both channels leaves the normalized pair fixed. Provide a pre-normalization skip path. Compare the `shortcut` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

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

- Seed 209 · 1.76129 · 1.52005 · 1.39838
- Seed 331 · 1.64137 · 1.48094 · 1.41091

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L4) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.18195 | 256/256 |
| `kernel` | 1.17902 | 256/256 |
| `bypass` | 1.18166 | 256/256 |
| `untie` | 1.18264 | 256/256 |
| `slope` | 1.18049 | 256/256 |
| `temperature` | 1.18212 | 256/256 |
| `shortcut` | 0.438568 | 0/256 |
| `logits` | 1.18129 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.18232 · 1.18157 | 1.18195 | 1.17912 · 1.19301 · 1.18164 | 1.18459 |
| **Repair** ✓ | 481 | 0.429617 · 0.44752 | 0.438568 | 0.456375 · 0.448003 · 0.455339 | 0.453239 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.743377 on validation and +0.731349 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.701643, +0.761055]. The required gains were 0.0118195 and 0.0118459, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.19055 and the selection averaged 0.451837. Signed gain was +0.738714 with a 95% paired interval of [+0.709663, +0.767764]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.dnn.probe-8118e2 .grove/probe-8118e2-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L4) · [Held-out scores](../../../results/research-refits.jsonl#L4) · [Replication](../../../results/research-replication.jsonl#L4) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

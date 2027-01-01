# Predict the correction for a cropped target

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Computer vision · `diagnosis.vision.probe-ab0a8e`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input is one signed 8 by 16 image with eight 4 by 4 sensor windows. Predict a calibrated scalar response. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic vision information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The central crop drops the exterior marker. Both tile interiors are identical. Route the outer strip into the head. Compare the `border` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **B** and locked the `border` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch g · Magnitude features make a negative image indistinguishable from its positive. |
| B | Branch d · The central crop drops the exterior marker. |
| C | Branch c · The edge filter is insensitive to a constant luminance shift. |
| D | Branch e · The patch average cancels a diagonal against its background. |
| E | Branch b · Strided subsampling misses one lattice phase. |
| F | Branch f · Max pooling saturates on isolated bright regions. |
| G | Branch a · Spatial averaging loses left versus right polarity. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.6439 · 1.36598 · 1.46079
- Seed 331 · 1.64571 · 1.39926 · 1.39964

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L49) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.18682 | 256/256 |
| `brightness` | 1.18701 | 256/256 |
| `alias` | 1.18732 | 256/256 |
| `texture` | 1.18574 | 256/256 |
| `lateral` | 1.18592 | 256/256 |
| `contrast` | 1.18509 | 256/256 |
| `diagonal` | 1.18808 | 256/256 |
| `border` | 0.475 | 0/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.18874 · 1.18489 | 1.18682 | 1.18025 · 1.1815 · 1.19477 | 1.18551 |
| **Repair** ✓ | 481 | 0.475494 · 0.474505 | 0.475 | 0.486374 · 0.526313 · 0.479782 | 0.49749 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.711817 on validation and +0.688018 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.612676, +0.76336]. The required gains were 0.0118682 and 0.0118551, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.18505 and the selection averaged 0.506257. Signed gain was +0.678797 with a 95% paired interval of [+0.64525, +0.712345]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.vision.probe-ab0a8e .grove/probe-ab0a8e-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L49) · [Held-out scores](../../../results/research-refits.jsonl#L49) · [Replication](../../../results/research-replication.jsonl#L49) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

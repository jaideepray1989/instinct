# Predict the correction for a cropped target

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Computer vision · `diagnosis.vision.probe-ab0a8e`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input is one signed 8 by 16 image with eight 4 by 4 sensor windows. Predict a calibrated scalar response. Each example has a shuffled twin with a different target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic vision information-loss experiment with paired interventions and a fixed-size neural readout.

**Evaluation** · Independent draws of shuffled pairs under the same intervention, with fresh nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The central crop drops the exterior marker. Both tile interiors are identical. Route the outer strip into the head. Compare the `border` adapter with the same head and optimizer. The other adapters preserve the colliding representations.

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

- Seed 209 · 1.04102 · 1.12994 · 1.00225
- Seed 331 · 1.03754 · 0.971914 · 0.943665

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L49) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 0.997629 | 256/256 |
| `brightness` | 0.997959 | 256/256 |
| `alias` | 0.997687 | 256/256 |
| `texture` | 0.997191 | 256/256 |
| `lateral` | 0.998161 | 256/256 |
| `contrast` | 0.996952 | 256/256 |
| `diagonal` | 0.9979 | 256/256 |
| `border` | 0.0414822 | 0/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 0.998694 · 0.996564 | 0.997629 | 1.00728 · 1.00796 · 1.00805 | 1.00776 |
| **Repair** ✓ | 481 | 0.0403698 · 0.0425946 | 0.0414822 | 0.0481102 · 0.0522458 · 0.0417879 | 0.0473813 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.956147 on validation and +0.96038 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.947011, +0.973749]. The required gains were 0.00997629 and 0.0100776, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.02138 and the selection averaged 0.0414025. Signed gain was +0.97998 with a 95% paired interval of [+0.965439, +0.994522]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.vision.probe-ab0a8e .grove/probe-ab0a8e-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L49) · [Held-out scores](../../../results/research-refits.jsonl#L49) · [Replication](../../../results/research-replication.jsonl#L49) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

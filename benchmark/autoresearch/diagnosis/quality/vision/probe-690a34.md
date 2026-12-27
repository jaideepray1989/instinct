# Estimate a camera alignment correction

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Computer vision · `diagnosis.vision.probe-690a34`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input is one signed 8 by 16 image with eight 4 by 4 sensor windows. Predict a calibrated scalar response. Each example has a shuffled twin with a different target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic vision information-loss experiment with paired interventions and a fixed-size neural readout.

**Evaluation** · Independent draws of shuffled pairs under the same intervention, with fresh nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Spatial averaging loses left versus right polarity. A horizontal reflection preserves the total response. Preserve one lateral region separately. Compare the `lateral` adapter with the same head and optimizer. The other adapters preserve the colliding representations.

The operator supplied the known diagnosis **A** and locked the `lateral` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch a · Spatial averaging loses left versus right polarity. |
| B | Branch e · The patch average cancels a diagonal against its background. |
| C | Branch g · Magnitude features make a negative image indistinguishable from its positive. |
| D | Branch f · Max pooling saturates on isolated bright regions. |
| E | Branch b · Strided subsampling misses one lattice phase. |
| F | Branch d · The central crop drops the exterior marker. |
| G | Branch c · The edge filter is insensitive to a constant luminance shift. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.22255 · 1.09765 · 1.01111
- Seed 331 · 1.11472 · 1.01534 · 1.06344

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L47) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.02393 | 256/256 |
| `lateral` | 0.0432005 | 0/256 |
| `alias` | 1.02397 | 256/256 |
| `texture` | 1.02391 | 256/256 |
| `diagonal` | 1.02424 | 256/256 |
| `border` | 1.02679 | 256/256 |
| `contrast` | 1.02789 | 256/256 |
| `brightness` | 1.02485 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.025 · 1.02287 | 1.02393 | 1.03098 · 1.0307 · 1.03602 | 1.03257 |
| **Repair** ✓ | 481 | 0.0429261 · 0.043475 | 0.0432005 | 0.0354993 · 0.0341658 · 0.0420896 | 0.0372516 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.980733 on validation and +0.995316 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.992058, +0.998574]. The required gains were 0.0102393 and 0.0103257, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.02702 and the selection averaged 0.0401127. Signed gain was +0.986911 with a 95% paired interval of [+0.975745, +0.998076]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.vision.probe-690a34 .grove/probe-690a34-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L47) · [Held-out scores](../../../results/research-refits.jsonl#L47) · [Replication](../../../results/research-replication.jsonl#L47) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

# Estimate the correction for a woven pattern

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Computer vision · `diagnosis.vision.probe-326fa5`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input is one signed 8 by 16 image with eight 4 by 4 sensor windows. Predict a calibrated scalar response. Each example has a shuffled twin with a different target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic vision information-loss experiment with paired interventions and a fixed-size neural readout.

**Evaluation** · Independent draws of shuffled pairs under the same intervention, with fresh nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Strided subsampling misses one lattice phase. Even coordinates are unchanged across the two patterns. Pool the complementary odd lattice. Compare the `alias` adapter with the same head and optimizer. The other adapters preserve the colliding representations.

The operator supplied the known diagnosis **G** and locked the `alias` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch f · Max pooling saturates on isolated bright regions. |
| B | Branch g · Magnitude features make a negative image indistinguishable from its positive. |
| C | Branch c · The edge filter is insensitive to a constant luminance shift. |
| D | Branch d · The central crop drops the exterior marker. |
| E | Branch e · The patch average cancels a diagonal against its background. |
| F | Branch a · Spatial averaging loses left versus right polarity. |
| G | Branch b · Strided subsampling misses one lattice phase. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.24561 · 1.00182 · 1.02849
- Seed 331 · 1.18607 · 1.06636 · 0.995422

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L46) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.03469 | 256/256 |
| `diagonal` | 1.03623 | 256/256 |
| `alias` | 0.040186 | 0/256 |
| `border` | 1.03466 | 256/256 |
| `brightness` | 1.03619 | 256/256 |
| `texture` | 1.03509 | 256/256 |
| `lateral` | 1.03496 | 256/256 |
| `contrast` | 1.03406 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.03462 · 1.03476 | 1.03469 | 1.00442 · 1.00293 · 1.00322 | 1.00352 |
| **Repair** ✓ | 481 | 0.04254 · 0.037832 | 0.040186 | 0.0313129 · 0.0346983 · 0.0341935 | 0.0334016 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.994506 on validation and +0.97012 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.963627, +0.976614]. The required gains were 0.0103469 and 0.0100352, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.02296 and the selection averaged 0.0369368. Signed gain was +0.986023 with a 95% paired interval of [+0.973052, +0.998993]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.vision.probe-326fa5 .grove/probe-326fa5-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L46) · [Held-out scores](../../../results/research-refits.jsonl#L46) · [Replication](../../../results/research-replication.jsonl#L46) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

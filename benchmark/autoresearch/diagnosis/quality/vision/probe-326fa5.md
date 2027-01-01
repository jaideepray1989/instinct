# Estimate the correction for a woven pattern

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Computer vision · `diagnosis.vision.probe-326fa5`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input is one signed 8 by 16 image with eight 4 by 4 sensor windows. Predict a calibrated scalar response. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic vision information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Strided subsampling misses one lattice phase. Even coordinates are unchanged across the two patterns. Pool the complementary odd lattice. Compare the `alias` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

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

- Seed 209 · 1.4131 · 1.42683 · 1.37579
- Seed 331 · 1.51509 · 1.33577 · 1.38817

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L46) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.18507 | 256/256 |
| `diagonal` | 1.18617 | 256/256 |
| `alias` | 0.505931 | 0/256 |
| `border` | 1.18552 | 256/256 |
| `brightness` | 1.18514 | 256/256 |
| `texture` | 1.18486 | 256/256 |
| `lateral` | 1.18652 | 256/256 |
| `contrast` | 1.19093 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.18646 · 1.18367 | 1.18507 | 1.18955 · 1.18863 · 1.18993 | 1.18937 |
| **Repair** ✓ | 481 | 0.505417 · 0.506445 | 0.505931 | 0.49117 · 0.482656 · 0.488104 | 0.48731 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.679136 on validation and +0.70206 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.692608, +0.711511]. The required gains were 0.0118507 and 0.0118937, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.17632 and the selection averaged 0.504332. Signed gain was +0.671992 with a 95% paired interval of [+0.666504, +0.67748]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.vision.probe-326fa5 .grove/probe-326fa5-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L46) · [Held-out scores](../../../results/research-refits.jsonl#L46) · [Replication](../../../results/research-replication.jsonl#L46) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

# Estimate a registration adjustment from a fiducial

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Computer vision · `diagnosis.vision.probe-24ef7e`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input is one signed 8 by 16 image with eight 4 by 4 sensor windows. Predict a calibrated scalar response. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic vision information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The patch average cancels a diagonal against its background. Both fiducials integrate to zero. Retain the diagonal as a separate spatial bin. Compare the `diagonal` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **C** and locked the `diagonal` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch g · Magnitude features make a negative image indistinguishable from its positive. |
| B | Branch c · The edge filter is insensitive to a constant luminance shift. |
| C | Branch e · The patch average cancels a diagonal against its background. |
| D | Branch f · Max pooling saturates on isolated bright regions. |
| E | Branch a · Spatial averaging loses left versus right polarity. |
| F | Branch b · Strided subsampling misses one lattice phase. |
| G | Branch d · The central crop drops the exterior marker. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.68428 · 1.44388 · 1.34016
- Seed 331 · 1.51351 · 1.4356 · 1.35901

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L45) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.18364 | 256/256 |
| `contrast` | 1.18313 | 256/256 |
| `lateral` | 1.18839 | 256/256 |
| `diagonal` | 0.494628 | 0/256 |
| `brightness` | 1.1919 | 256/256 |
| `border` | 1.18365 | 256/256 |
| `texture` | 1.18289 | 256/256 |
| `alias` | 1.18671 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.17965 · 1.18763 | 1.18364 | 1.19056 · 1.18783 · 1.1719 | 1.18343 |
| **Repair** ✓ | 481 | 0.501775 · 0.48748 | 0.494628 | 0.491834 · 0.495413 · 0.495543 | 0.494263 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.689013 on validation and +0.689164 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.660513, +0.717815]. The required gains were 0.0118364 and 0.0118343, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.18263 and the selection averaged 0.508809. Signed gain was +0.673825 with a 95% paired interval of [+0.652462, +0.695189]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.vision.probe-24ef7e .grove/probe-24ef7e-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L45) · [Held-out scores](../../../results/research-refits.jsonl#L45) · [Replication](../../../results/research-replication.jsonl#L45) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

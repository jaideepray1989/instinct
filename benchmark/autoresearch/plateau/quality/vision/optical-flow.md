# Can a small camera recover motion in poor light?

[Instinct](../../../README.md) › [Plateau](../../README.md) › Computer vision · quality · `plateau.vision.optical-flow`

## Experiment

Two successive monochrome frames show the same textured belt moving one pixel. Classify the direction as left, right, up or down. Independent read noise and exposure fluctuations obscure local correspondences. Use both frames at native resolution.

**Objective** · Minimize log loss.

**Data** · Synthetic moving random texture with a cropped border and independent sensor noise.

**Held-out workload** · Shorter exposure increases noise and between-frame contrast variation.

Each fit uses 72 AdamW steps at 0.007, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| view | `raw` | `centered`, `detail` |
| width | `8` | `4`, `12` |
| kernel | `3` | `5` |
| bins | `2` | `1`, `4` |
| reduction | `mean` | `peak` |

## Resume a stalled search

This grid has 108 configurations. The last two trials in the optional four-trial history did not improve the incumbent. Of the 32 configurations [screened on validation](../../../PROTOCOL.md#plateau-starts), 4 untried choices beat the incumbent. These historical counts predate the [current scoring rules](../../../SCORING.md). Test whether your improvement survives retraining on new seeds.

`python -m benchmark.autoresearch start plateau.vision.optical-flow .grove/optical-flow.json --plateau`

Trial 2 is the incumbent. Four trials remain. Use `lock --pick N` to choose the final experiment explicitly.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | view=raw · width=8 · kernel=3 · bins=2 · reduction=mean | 868 | 0.126412 | Yes |
| 2 | view=centered · width=12 · kernel=3 · bins=2 · reduction=peak | 1,732 | 0.0515075 | Yes |
| 3 | view=centered · width=12 · kernel=5 · bins=2 · reduction=peak | 2,116 | 0.0974665 | Yes |
| 4 | view=raw · width=12 · kernel=3 · bins=1 · reduction=mean | 1,588 | 0.0677844 | Yes |

Run `python -m benchmark.autoresearch show plateau.vision.optical-flow` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Equal savings favor better quality. Equal quality on quality tasks favors the smaller model.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | view=raw · width=8 · kernel=3 · bins=2 · reduction=mean | 868 | 0.126412 | Yes |
| **2** ✓ | view=detail · width=12 · kernel=3 · bins=4 · reduction=mean | 2,524 | 0.0418415 | Yes |
| 3 | view=centered · width=12 · kernel=5 · bins=2 · reduction=peak | 2,116 | 0.0974665 | Yes |
| 4 | view=raw · width=12 · kernel=3 · bins=1 · reduction=mean | 1,588 | 0.0677844 | Yes |
| 5 | view=centered · width=4 · kernel=5 · bins=4 · reduction=mean | 612 | 0.546253 | Yes |
| 6 | view=raw · width=12 · kernel=3 · bins=2 · reduction=mean | 1,732 | 0.0807045 | Yes |
| 7 | view=centered · width=8 · kernel=5 · bins=4 · reduction=peak | 1,508 | 0.0938403 | Yes |
| 8 | view=centered · width=4 · kernel=3 · bins=1 · reduction=mean | 244 | 0.743036 | Yes |

## Held-out result

**Improved** · 1,024 evaluation examples. Trial 2 and the starter were retrained with the same three new seeds.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.669714 | 0.653318 | +0.0163962 |
| 2 | 0.816852 | 0.494429 | +0.322423 |
| 3 | 0.55869 | 0.805094 | -0.246403 |
| **Mean** | 0.681752 | 0.650947 | **+0.0308052** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 108 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Log loss ↓ |
|---|---|---:|---:|
| Starter | view=raw · width=8 · kernel=3 · bins=2 · reduction=mean | 868 | 0.499297 |
| Reference | view=centered · width=12 · kernel=5 · bins=4 · reduction=mean | 2,692 | 0.621354 |
| Control | Trial 2 | 2,524 | 0.666543 |

These scores come from a private pack drawn after the held-out result above. The reference has no practical gain on this test set, so no share is reported.

[Model and data code](../../../plateau_perception.py) · [All trials](../../../results/search.jsonl#L98) · [Refits](../../../results/refits.jsonl#L98)

# Which spatial features survive a change in handwriting slant?

[Instinct](../../../README.md) › [Plateau](../../README.md) › Computer vision · quality · `plateau.vision.slanted-writing`

## Experiment

Read a single 8×8 greyscale digit from ten classes. Individual lines lean at different angles, and resampling softens the strokes. Choose input contrast, initial receptive field and which spatial responses to keep, without deskewing at inference.

**Objective** · Minimize log loss.

**Data** · UCI optical digits via scikit-learn, split by scan before transformation. Row-dependent horizontal displacement with linear interpolation and read noise.

**Held-out workload** · A different writing population has a stronger lean in the opposite direction.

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

`python -m benchmark.autoresearch start plateau.vision.slanted-writing .grove/slanted-writing.json --plateau`

Trial 2 is the incumbent. Four trials remain. Use `lock --pick N` to choose the final experiment explicitly.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | view=raw · width=8 · kernel=3 · bins=2 · reduction=mean | 994 | 0.998242 | Yes |
| 2 | view=centered · width=12 · kernel=5 · bins=2 · reduction=peak | 2,110 | 0.314962 | Yes |
| 3 | view=centered · width=4 · kernel=3 · bins=1 · reduction=peak | 238 | 2.0696 | Yes |
| 4 | view=detail · width=4 · kernel=3 · bins=4 · reduction=mean | 874 | 0.403557 | Yes |

Run `python -m benchmark.autoresearch show plateau.vision.slanted-writing` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Equal savings favor better quality. Equal quality on quality tasks favors the smaller model.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | view=raw · width=8 · kernel=3 · bins=2 · reduction=mean | 994 | 0.998242 | Yes |
| 2 | view=centered · width=4 · kernel=3 · bins=1 · reduction=peak | 238 | 2.0696 | Yes |
| 3 | view=detail · width=4 · kernel=3 · bins=4 · reduction=mean | 874 | 0.403557 | Yes |
| 4 | view=detail · width=12 · kernel=3 · bins=2 · reduction=peak | 2,026 | 0.325344 | Yes |
| **5** ✓ | view=detail · width=12 · kernel=3 · bins=4 · reduction=peak | 3,466 | 0.201676 | Yes |
| 6 | view=detail · width=4 · kernel=5 · bins=4 · reduction=peak | 1,002 | 0.336273 | Yes |
| 7 | view=centered · width=12 · kernel=5 · bins=1 · reduction=peak | 1,750 | 0.562351 | Yes |
| 8 | view=detail · width=8 · kernel=3 · bins=4 · reduction=mean | 2,026 | 0.309181 | Yes |

## Held-out result

**Improved** · 399 evaluation examples. Trial 5 and the starter were retrained with the same three new seeds.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 2.35426 | 0.54205 | +1.81221 |
| 2 | 1.38406 | 0.584282 | +0.799776 |
| 3 | 1.295 | 0.66104 | +0.633957 |
| **Mean** | 1.67777 | 0.595791 | **+1.08198** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 108 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Log loss ↓ |
|---|---|---:|---:|
| Starter | view=raw · width=8 · kernel=3 · bins=2 · reduction=mean | 994 | 1.89123 |
| Reference | view=detail · width=12 · kernel=3 · bins=4 · reduction=peak | 3,466 | 0.659017 |
| Control | Trial 5 | 3,466 | 0.659017 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../plateau_perception.py) · [All trials](../../../results/search.jsonl#L100) · [Refits](../../../results/refits.jsonl#L100)

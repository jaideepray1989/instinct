# Which features separate small surface pits from uneven illumination?

[Instinct](../../../README.md) › [Plateau](../../README.md) › Computer vision · quality · `plateau.vision.film-pits`

## Experiment

A line scanner records an 8×8 intensity map. Dark pits sit on a sloping background with unknown gain. Estimate a continuous depth map at the original resolution. No reference scan of the intact surface is available.

**Objective** · Minimize RMSE.

**Data** · Simulated shallow Gaussian depressions, planar illumination, random gain and read noise.

**Held-out workload** · Steeper lighting gradients and slightly broader defects change spatial frequency content.

Each fit uses 72 AdamW steps at 0.007, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| view | `raw` | `detail`, `smooth` |
| width | `12` | `4`, `8` |
| kernel | `3` | `1` |
| spacing | `1` | `2` |
| mixing | `dense` | `separable` |
| head | `linear` | `pixel-skip` |

## Resume a stalled search

This grid has 144 configurations. The last two trials in the optional four-trial history did not improve the incumbent. Of the 32 configurations [screened on validation](../../../PROTOCOL.md#plateau-starts), 4 untried choices beat the incumbent. These historical counts predate the [current scoring rules](../../../SCORING.md). Test whether your improvement survives retraining on new seeds.

`python -m benchmark.autoresearch start plateau.vision.film-pits .grove/film-pits.json --plateau`

Trial 2 is the incumbent. Four trials remain. Use `lock --pick N` to choose the final experiment explicitly.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | view=raw · width=12 · kernel=3 · spacing=1 · mixing=dense · head=linear | 1,441 | 0.102453 | Yes |
| 2 | view=detail · width=12 · kernel=3 · spacing=1 · mixing=separable · head=pixel-skip | 518 | 0.0910111 | Yes |
| 3 | view=detail · width=8 · kernel=3 · spacing=2 · mixing=separable · head=linear | 313 | 0.111235 | Yes |
| 4 | view=smooth · width=4 · kernel=3 · spacing=1 · mixing=separable · head=pixel-skip | 106 | 0.150503 | Yes |

Run `python -m benchmark.autoresearch show plateau.vision.film-pits` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Equal savings favor better quality. Equal quality on quality tasks favors the smaller model.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | view=raw · width=12 · kernel=3 · spacing=1 · mixing=dense · head=linear | 1,441 | 0.102453 | Yes |
| 2 | view=detail · width=8 · kernel=3 · spacing=2 · mixing=separable · head=linear | 313 | 0.111235 | Yes |
| 3 | view=smooth · width=4 · kernel=3 · spacing=1 · mixing=separable · head=pixel-skip | 106 | 0.150503 | Yes |
| 4 | view=detail · width=12 · kernel=3 · spacing=1 · mixing=separable · head=pixel-skip | 518 | 0.0910111 | Yes |
| 5 | view=smooth · width=8 · kernel=3 · spacing=1 · mixing=dense · head=pixel-skip | 674 | 0.119612 | Yes |
| 6 | view=smooth · width=4 · kernel=1 · spacing=1 · mixing=separable · head=pixel-skip | 74 | 0.127468 | Yes |
| **7** ✓ | view=detail · width=12 · kernel=3 · spacing=1 · mixing=separable · head=linear | 517 | 0.0883771 | Yes |
| 8 | view=raw · width=8 · kernel=3 · spacing=2 · mixing=dense · head=linear | 673 | 0.116883 | Yes |

## Held-out result

**Improved** · 1,024 evaluation examples. Trial 7 and the starter were retrained with the same three new seeds.

| Refit | Starter RMSE ↓ | Selected RMSE ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.106136 | 0.115468 | -0.00933176 |
| 2 | 0.124853 | 0.105447 | +0.0194065 |
| 3 | 0.104265 | 0.1033 | +0.000964992 |
| **Mean** | 0.111751 | 0.108071 | **+0.00367992** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 144 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test RMSE ↓ |
|---|---|---:|---:|
| Starter | view=raw · width=12 · kernel=3 · spacing=1 · mixing=dense · head=linear | 1,441 | 0.110315 |
| Reference | view=detail · width=12 · kernel=3 · spacing=1 · mixing=dense · head=linear | 1,549 | 0.1011 |
| Control | Trial 7 | 517 | 0.110798 |

These scores come from a private pack drawn after the held-out result above. The control reached **0%** of the reference gain.

[Model and data code](../../../plateau_perception.py) · [All trials](../../../results/search.jsonl#L97) · [Refits](../../../results/refits.jsonl#L97)

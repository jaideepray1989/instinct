# How should two scanners with independent banding errors be fused?

[Instinct](../../../README.md) › [Plateau](../../README.md) › Computer vision · quality · `plateau.vision.scanner-bands`

## Experiment

Two aligned instruments observe the same handwritten glyph. Unstable amplifier offsets form horizontal bands in the first scan and vertical bands in the second. Recover a single 8×8 greyscale image. Score all pixels against the original intensities.

**Objective** · Minimize RMSE.

**Data** · UCI optical digits via scikit-learn, split by scan before transformation. Paired row and column offset fields, independent read noise and saturation.

**Held-out workload** · The second instrument develops substantially stronger vertical banding.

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

This grid has 144 configurations. The last two trials in the optional four-trial history did not improve the incumbent. Of the 32 configurations [screened on validation](../../../PROTOCOL.md#plateau-starts), 2 untried choices beat the incumbent. These historical counts predate the [current scoring rules](../../../SCORING.md). Test whether your improvement survives retraining on new seeds.

`python -m benchmark.autoresearch start plateau.vision.scanner-bands .grove/scanner-bands.json --plateau`

Trial 2 is the incumbent. Four trials remain. Use `lock --pick N` to choose the final experiment explicitly.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | view=raw · width=12 · kernel=3 · spacing=1 · mixing=dense · head=linear | 1,549 | 0.109033 | Yes |
| 2 | view=detail · width=4 · kernel=1 · spacing=1 · mixing=dense · head=pixel-skip | 175 | 0.099779 | Yes |
| 3 | view=detail · width=8 · kernel=1 · spacing=2 · mixing=dense · head=pixel-skip | 635 | 0.1244 | Yes |
| 4 | view=smooth · width=4 · kernel=1 · spacing=2 · mixing=dense · head=linear | 165 | 0.230745 | Yes |

Run `python -m benchmark.autoresearch show plateau.vision.scanner-bands` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Equal savings favor better quality. Equal quality on quality tasks favors the smaller model.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| **1** ✓ | view=raw · width=12 · kernel=3 · spacing=1 · mixing=dense · head=linear | 1,549 | 0.109033 | Yes |
| 2 | view=detail · width=8 · kernel=1 · spacing=2 · mixing=dense · head=pixel-skip | 635 | 0.1244 | Yes |
| 3 | view=smooth · width=4 · kernel=1 · spacing=2 · mixing=dense · head=linear | 165 | 0.230745 | Yes |
| 4 | view=raw · width=8 · kernel=3 · spacing=1 · mixing=dense · head=pixel-skip | 747 | 0.125822 | Yes |
| 5 | view=smooth · width=8 · kernel=3 · spacing=1 · mixing=separable · head=pixel-skip | 315 | 0.114291 | Yes |
| 6 | view=raw · width=4 · kernel=3 · spacing=2 · mixing=dense · head=linear | 229 | 0.190617 | Yes |
| 7 | view=smooth · width=12 · kernel=3 · spacing=1 · mixing=dense · head=linear | 1,549 | 0.220011 | Yes |
| 8 | view=smooth · width=4 · kernel=3 · spacing=1 · mixing=dense · head=pixel-skip | 231 | 0.182032 | Yes |

## Held-out result

**Starter retained** · 399 evaluation examples. The unchanged starter is the selected model, so each fit is reused.

| Refit | Starter RMSE ↓ | Selected RMSE ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.16175 | 0.16175 | +0 |
| 2 | 0.140296 | 0.140296 | +0 |
| 3 | 0.144376 | 0.144376 | +0 |
| **Mean** | 0.148807 | 0.148807 | **+0** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 144 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test RMSE ↓ |
|---|---|---:|---:|
| Starter | view=raw · width=12 · kernel=3 · spacing=1 · mixing=dense · head=linear | 1,549 | 0.133135 |
| Reference | view=detail · width=8 · kernel=3 · spacing=2 · mixing=separable · head=pixel-skip | 459 | 0.130344 |
| Control | Trial 1 | 1,549 | 0.133135 |

These scores come from a private pack drawn after the held-out result above. The control reached **0%** of the reference gain.

[Model and data code](../../../plateau_perception.py) · [All trials](../../../results/search.jsonl#L99) · [Refits](../../../results/refits.jsonl#L99)

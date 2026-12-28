# How compact can a two-dye microscopy decoder be?

[Instinct](../../../README.md) › [Plateau](../../README.md) › Computer vision · perf · `plateau.vision.dye-unmixing`

## Experiment

Two fluorescent dyes overlap spatially. A three-channel camera measures different mixtures of both. Estimate the concentration map of the first dye on an 8×8 grid. Preserve a learned spatial decoder and all three input channels.

**Objective** · Minimize model elements. Mean RMSE may worsen by at most 5% relative against the paired starter.

**Data** · Simulated overlapping emitters, fixed cross-channel mixing, read noise and clipping.

**Held-out workload** · The interfering dye becomes brighter and its distribution overlaps more strongly.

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

This grid has 144 configurations. The last two trials in the optional four-trial history did not improve the incumbent. Of the 32 configurations [screened on validation](../../../PROTOCOL.md#plateau-starts), 1 untried choice beat the incumbent. These historical counts predate the [current scoring rules](../../../SCORING.md). Test whether your improvement survives retraining on new seeds.

`python -m benchmark.autoresearch start plateau.vision.dye-unmixing .grove/dye-unmixing.json --plateau`

Trial 2 is the incumbent. Four trials remain. Use `lock --pick N` to choose the final experiment explicitly.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | view=raw · width=12 · kernel=3 · spacing=1 · mixing=dense · head=linear | 1,657 | 0.045267 | Yes |
| 2 | view=detail · width=8 · kernel=3 · spacing=1 · mixing=dense · head=pixel-skip | 1,036 | 0.0449817 | Yes |
| 3 | view=smooth · width=4 · kernel=3 · spacing=2 · mixing=dense · head=pixel-skip | 268 | 0.0614122 | No |
| 4 | view=raw · width=4 · kernel=3 · spacing=2 · mixing=dense · head=pixel-skip | 268 | 0.0486664 | No |

Run `python -m benchmark.autoresearch show plateau.vision.dye-unmixing` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Equal savings favor better quality. Equal quality on quality tasks favors the smaller model.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| **1** ✓ | view=raw · width=12 · kernel=3 · spacing=1 · mixing=dense · head=linear | 1,657 | 0.045267 | Yes |
| 2 | view=smooth · width=4 · kernel=3 · spacing=2 · mixing=dense · head=pixel-skip | 268 | 0.0614122 | No |
| 3 | view=raw · width=4 · kernel=3 · spacing=2 · mixing=dense · head=pixel-skip | 268 | 0.0486664 | No |
| 4 | view=smooth · width=4 · kernel=1 · spacing=1 · mixing=separable · head=linear | 81 | 0.147463 | No |
| 5 | view=smooth · width=12 · kernel=3 · spacing=2 · mixing=dense · head=pixel-skip | 1,660 | 0.0754077 | No |
| 6 | view=raw · width=8 · kernel=3 · spacing=1 · mixing=separable · head=pixel-skip | 388 | 0.068753 | No |
| 7 | view=smooth · width=4 · kernel=1 · spacing=2 · mixing=dense · head=pixel-skip | 172 | 0.0676855 | No |
| 8 | view=detail · width=8 · kernel=1 · spacing=2 · mixing=separable · head=pixel-skip | 220 | 0.0615113 | No |

## Held-out result

**Starter retained** · 1,024 evaluation examples. The unchanged starter is the selected model, so each fit is reused.

| Refit | Starter RMSE ↓ | Selected RMSE ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.0588007 | 0.0588007 | +0 |
| 2 | 0.0476748 | 0.0476748 | +0 |
| 3 | 0.048664 | 0.048664 | +0 |
| **Mean** | 0.0517132 | 0.0517132 | **+0** |

Model size changed from 1,657 to 1,657 elements (0.0% saved). The quality gate passed.

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 144 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test RMSE ↓ |
|---|---|---:|---:|
| Starter | view=raw · width=12 · kernel=3 · spacing=1 · mixing=dense · head=linear | 1,657 | 0.0467752 |
| Reference | view=detail · width=4 · kernel=1 · spacing=1 · mixing=dense · head=pixel-skip | 184 | 0.0750235 |
| Control | Trial 1 | 1,657 | 0.0467752 |

These scores come from a private pack drawn after the held-out result above. The reference has no practical gain on this test set, so no share is reported.

[Model and data code](../../../plateau_perception.py) · [All trials](../../../results/search.jsonl#L96) · [Refits](../../../results/refits.jsonl#L96)

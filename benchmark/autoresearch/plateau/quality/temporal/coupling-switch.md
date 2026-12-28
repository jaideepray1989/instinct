# Did two instruments become more or less coupled?

[Instinct](../../../README.md) › [Plateau](../../README.md) › Time series · quality · `plateau.temporal.coupling-switch`

## Experiment

Two meters share a disturbance of changing strength. From 24 synchronized pairs, classify whether their coupling rose, fell or stayed level. The location of a possible switch and the instrument offsets are unknown.

**Objective** · Minimize log loss.

**Data** · Simulated paired Gaussian measurements with sample noise, unknown gains and changing correlation.

**Held-out workload** · Change points move toward the ends of the recording and the two gains diverge.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| view | `paired` | `standardize`, `agreement`, `local-energy` |
| kernel | `3` | `5` |
| readout | `mean` | `extrema`, `attention` |
| activation | `silu` | `tanh` |
| width | `24` | `16`, `8` |

## Resume a stalled search

This grid has 144 configurations. The last two trials in the optional four-trial history did not improve the incumbent. Of the 32 configurations [screened on validation](../../../PROTOCOL.md#plateau-starts), 4 untried choices beat the incumbent. These historical counts predate the [current scoring rules](../../../SCORING.md). Test whether your improvement survives retraining on new seeds.

`python -m benchmark.autoresearch start plateau.temporal.coupling-switch .grove/coupling-switch.json --plateau`

Trial 2 is the incumbent. Four trials remain. Use `lock --pick N` to choose the final experiment explicitly.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | view=paired · kernel=3 · readout=mean · activation=silu · width=24 | 2,667 | 0.366936 | Yes |
| 2 | view=local-energy · kernel=3 · readout=attention · activation=silu · width=24 | 2,691 | 0.25055 | Yes |
| 3 | view=local-energy · kernel=5 · readout=extrema · activation=tanh · width=16 | 1,619 | 0.259332 | Yes |
| 4 | view=paired · kernel=3 · readout=mean · activation=silu · width=8 | 379 | 0.873716 | Yes |

Run `python -m benchmark.autoresearch show plateau.temporal.coupling-switch` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Equal savings favor better quality. Equal quality on quality tasks favors the smaller model.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | view=paired · kernel=3 · readout=mean · activation=silu · width=24 | 2,667 | 0.366936 | Yes |
| **2** ✓ | view=local-energy · kernel=5 · readout=extrema · activation=tanh · width=16 | 1,619 | 0.259332 | Yes |
| 3 | view=paired · kernel=3 · readout=mean · activation=silu · width=8 | 379 | 0.873716 | Yes |
| 4 | view=standardize · kernel=3 · readout=mean · activation=tanh · width=16 | 1,267 | 0.281015 | Yes |
| 5 | view=agreement · kernel=3 · readout=attention · activation=tanh · width=8 | 387 | 0.35055 | Yes |
| 6 | view=paired · kernel=5 · readout=attention · activation=tanh · width=24 | 2,835 | 0.353944 | Yes |
| 7 | view=paired · kernel=5 · readout=attention · activation=silu · width=8 | 435 | 0.723863 | Yes |
| 8 | view=paired · kernel=5 · readout=extrema · activation=tanh · width=8 | 491 | 0.591413 | Yes |

## Held-out result

**Improved** · 768 evaluation examples. Trial 2 and the starter were retrained with the same three new seeds.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.898295 | 0.407181 | +0.491113 |
| 2 | 0.84096 | 0.439716 | +0.401244 |
| 3 | 0.998195 | 0.416526 | +0.58167 |
| **Mean** | 0.912483 | 0.421141 | **+0.491342** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 144 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Log loss ↓ |
|---|---|---:|---:|
| Starter | view=paired · kernel=3 · readout=mean · activation=silu · width=24 | 2,667 | 0.925977 |
| Reference | view=local-energy · kernel=5 · readout=mean · activation=silu · width=16 | 1,363 | 0.428729 |
| Control | Trial 2 | 1,619 | 0.567816 |

These scores come from a private pack drawn after the held-out result above. The control reached **72%** of the reference gain.

[Model and data code](../../../plateau_structured.py) · [All trials](../../../results/search.jsonl#L92) · [Refits](../../../results/refits.jsonl#L92)

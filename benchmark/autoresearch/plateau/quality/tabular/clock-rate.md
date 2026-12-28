# Which representation transfers across a pricing schedule?

[Instinct](../../../README.md) › [Plateau](../../README.md) › Tabular models · quality · `plateau.tabular.clock-rate`

## Experiment

A row contains fractional time of day, fractional day of week and four standardized market indicators. Predict whether a customer accepts a quote. Demand varies smoothly across the clock boundary, and timing interacts with congestion.

**Objective** · Minimize log loss.

**Data** · Simulated noisy binary choices with weekly and daily harmonics and congestion effects.

**Held-out workload** · A larger share of quotes arrives around midnight rather than in the middle of the day.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| view | `linear` | `cycle`, `harmonics`, `periodic-bins` |
| block | `dense` | `gated`, `bilinear` |
| skip | `none` | `linear` |
| activation | `silu` | `tanh` |
| width | `24` | `16`, `8` |

## Resume a stalled search

This grid has 144 configurations. The last two trials in the optional four-trial history did not improve the incumbent. Of the 32 configurations [screened on validation](../../../PROTOCOL.md#plateau-starts), 4 untried choices beat the incumbent. These historical counts predate the [current scoring rules](../../../SCORING.md). Test whether your improvement survives retraining on new seeds.

`python -m benchmark.autoresearch start plateau.tabular.clock-rate .grove/clock-rate.json --plateau`

Trial 2 is the incumbent. Four trials remain. Use `lock --pick N` to choose the final experiment explicitly.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | view=linear · block=dense · skip=none · activation=silu · width=24 | 218 | 0.651545 | Yes |
| 2 | view=harmonics · block=bilinear · skip=linear · activation=tanh · width=16 | 474 | 0.482391 | Yes |
| 3 | view=periodic-bins · block=dense · skip=linear · activation=tanh · width=8 | 226 | 0.526867 | Yes |
| 4 | view=periodic-bins · block=gated · skip=linear · activation=tanh · width=24 | 1,098 | 0.499533 | Yes |

Run `python -m benchmark.autoresearch show plateau.tabular.clock-rate` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Equal savings favor better quality. Equal quality on quality tasks favors the smaller model.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | view=linear · block=dense · skip=none · activation=silu · width=24 | 218 | 0.651545 | Yes |
| 2 | view=periodic-bins · block=dense · skip=linear · activation=tanh · width=8 | 226 | 0.526867 | Yes |
| 3 | view=periodic-bins · block=gated · skip=linear · activation=tanh · width=24 | 1,098 | 0.499533 | Yes |
| 4 | view=cycle · block=gated · skip=none · activation=tanh · width=16 | 322 | 0.512876 | Yes |
| 5 | view=harmonics · block=dense · skip=none · activation=tanh · width=16 | 242 | 0.524056 | Yes |
| **6** ✓ | view=periodic-bins · block=bilinear · skip=none · activation=silu · width=16 | 706 | 0.485274 | Yes |
| 7 | view=linear · block=bilinear · skip=none · activation=silu · width=16 | 258 | 0.650458 | Yes |
| 8 | view=cycle · block=bilinear · skip=none · activation=silu · width=8 | 162 | 0.487982 | Yes |

## Held-out result

**Improved** · 768 evaluation examples. Trial 6 and the starter were retrained with the same three new seeds.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.664218 | 0.439053 | +0.225165 |
| 2 | 0.668676 | 0.456515 | +0.212161 |
| 3 | 0.668926 | 0.458966 | +0.209959 |
| **Mean** | 0.667273 | 0.451511 | **+0.215762** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 144 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Log loss ↓ |
|---|---|---:|---:|
| Starter | view=linear · block=dense · skip=none · activation=silu · width=24 | 218 | 0.708025 |
| Reference | view=harmonics · block=bilinear · skip=none · activation=tanh · width=8 | 226 | 0.479784 |
| Control | Trial 6 | 706 | 0.469956 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../plateau_structured.py) · [All trials](../../../results/search.jsonl#L90) · [Refits](../../../results/refits.jsonl#L90)

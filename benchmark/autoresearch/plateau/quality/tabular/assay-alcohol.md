# Can secondary assays substitute for a missing alcohol assay?

[Instinct](../../../README.md) › [Plateau](../../README.md) › Tabular models · quality · `plateau.tabular.assay-alcohol`

## Experiment

Predict standardized alcohol content from the twelve remaining standardized wine measurements in their original order. Cultivar labels are unavailable to the network. Instruments may clip an unusually high or low reading.

**Objective** · Minimize RMSE.

**Data** · UCI Wine via scikit-learn, 178 samples split 60/20/20 by stratified row. Alcohol is removed from inputs. All means and scales are fitted on training rows.

**Held-out workload** · Independent held-out rows measured with tighter instrument saturation limits.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| view | `raw` | `signed-log`, `quadratic`, `hinges` |
| block | `dense` | `gated`, `bilinear` |
| skip | `none` | `linear` |
| activation | `silu` | `tanh` |
| width | `24` | `16`, `8` |

## Resume a stalled search

This grid has 144 configurations. The last two trials in the optional four-trial history did not improve the incumbent. Of the 32 configurations [screened on validation](../../../PROTOCOL.md#plateau-starts), 3 untried choices beat the incumbent. These historical counts predate the [current scoring rules](../../../SCORING.md). Test whether your improvement survives retraining on new seeds.

`python -m benchmark.autoresearch start plateau.tabular.assay-alcohol .grove/assay-alcohol.json --plateau`

Trial 2 is the incumbent. Four trials remain. Use `lock --pick N` to choose the final experiment explicitly.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | view=raw · block=dense · skip=none · activation=silu · width=24 | 337 | 0.613382 | Yes |
| 2 | view=signed-log · block=gated · skip=none · activation=tanh · width=8 | 217 | 0.613264 | Yes |
| 3 | view=hinges · block=bilinear · skip=none · activation=tanh · width=16 | 1,201 | 0.729991 | Yes |
| 4 | view=raw · block=gated · skip=linear · activation=tanh · width=8 | 229 | 0.614795 | Yes |

Run `python -m benchmark.autoresearch show plateau.tabular.assay-alcohol` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Equal savings favor better quality. Equal quality on quality tasks favors the smaller model.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| **1** ✓ | view=raw · block=dense · skip=none · activation=silu · width=24 | 337 | 0.613382 | Yes |
| 2 | view=hinges · block=bilinear · skip=none · activation=tanh · width=16 | 1,201 | 0.729991 | Yes |
| 3 | view=raw · block=gated · skip=linear · activation=tanh · width=8 | 229 | 0.614795 | Yes |
| 4 | view=hinges · block=dense · skip=linear · activation=silu · width=8 | 341 | 0.680982 | Yes |
| 5 | view=quadratic · block=dense · skip=linear · activation=tanh · width=8 | 233 | 0.741994 | Yes |
| 6 | view=hinges · block=gated · skip=none · activation=silu · width=8 | 601 | 0.615968 | Yes |
| 7 | view=signed-log · block=gated · skip=linear · activation=tanh · width=24 | 661 | 0.61815 | Yes |
| 8 | view=quadratic · block=dense · skip=linear · activation=tanh · width=16 | 441 | 0.749036 | Yes |

## Held-out result

**Starter retained** · 36 evaluation examples. The unchanged starter is the selected model, so each fit is reused.

| Refit | Starter RMSE ↓ | Selected RMSE ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.71465 | 0.71465 | +0 |
| 2 | 0.68909 | 0.68909 | +0 |
| 3 | 0.67301 | 0.67301 | +0 |
| **Mean** | 0.69225 | 0.69225 | **+0** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 144 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test RMSE ↓ |
|---|---|---:|---:|
| Starter | view=raw · block=dense · skip=none · activation=silu · width=24 | 337 | 0.707946 |
| Reference | view=signed-log · block=bilinear · skip=none · activation=silu · width=8 | 217 | 0.704991 |
| Control | Trial 1 | 337 | 0.707946 |

These scores come from a private pack drawn after the held-out result above. The reference has no practical gain on this test set, so no share is reported.

[Model and data code](../../../plateau_structured.py) · [All trials](../../../results/search.jsonl#L89) · [Refits](../../../results/refits.jsonl#L89)

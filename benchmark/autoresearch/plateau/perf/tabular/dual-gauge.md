# Which compact network can reconcile two disagreeing gauges?

[Instinct](../../../README.md) › [Plateau](../../README.md) › Tabular models · perf · `plateau.tabular.dual-gauge`

## Experiment

Two vendors report the same six quantities. A row stores six readings from each, followed by two positive uncertainty estimates in vendor order. Predict a continuous quality score without access to reference measurements or a third vendor.

**Objective** · Minimize model elements. Mean RMSE may worsen by at most 5% relative against the paired starter.

**Data** · Simulated paired instruments with unequal, sample-dependent noise and a nonlinear quality target.

**Held-out workload** · The second vendor becomes the more precise source on most inspections.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| view | `stack` | `consensus`, `precision`, `sort-confidence` |
| block | `dense` | `gated`, `bilinear` |
| skip | `none` | `linear` |
| activation | `silu` | `tanh` |
| width | `24` | `16`, `8` |

## Resume a stalled search

This grid has 144 configurations. The last two trials in the optional four-trial history did not improve the incumbent. Of the 32 configurations [screened on validation](../../../PROTOCOL.md#plateau-starts), 4 untried choices beat the incumbent. These historical counts predate the [current scoring rules](../../../SCORING.md). Test whether your improvement survives retraining on new seeds.

`python -m benchmark.autoresearch start plateau.tabular.dual-gauge .grove/dual-gauge.json --plateau`

Trial 2 is the incumbent. Four trials remain. Use `lock --pick N` to choose the final experiment explicitly.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | view=stack · block=dense · skip=none · activation=silu · width=24 | 385 | 0.662785 | Yes |
| 2 | view=stack · block=dense · skip=linear · activation=silu · width=16 | 271 | 0.676062 | Yes |
| 3 | view=stack · block=bilinear · skip=linear · activation=silu · width=24 | 759 | 0.615708 | Yes |
| 4 | view=sort-confidence · block=bilinear · skip=none · activation=silu · width=16 | 497 | 0.440426 | Yes |

Run `python -m benchmark.autoresearch show plateau.tabular.dual-gauge` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Equal savings favor better quality. Equal quality on quality tasks favors the smaller model.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | view=stack · block=dense · skip=none · activation=silu · width=24 | 385 | 0.662785 | Yes |
| 2 | view=stack · block=bilinear · skip=linear · activation=silu · width=24 | 759 | 0.615708 | Yes |
| 3 | view=sort-confidence · block=bilinear · skip=none · activation=silu · width=16 | 497 | 0.440426 | Yes |
| **4** ✓ | view=precision · block=dense · skip=none · activation=tanh · width=24 | 337 | 0.682215 | Yes |
| 5 | view=sort-confidence · block=bilinear · skip=linear · activation=silu · width=24 | 759 | 0.408136 | Yes |
| 6 | view=consensus · block=gated · skip=none · activation=tanh · width=16 | 433 | 0.823639 | No |
| 7 | view=stack · block=dense · skip=none · activation=tanh · width=24 | 385 | 0.798338 | No |
| 8 | view=stack · block=gated · skip=none · activation=tanh · width=16 | 497 | 0.685428 | Yes |

## Held-out result

**Improved** · 768 evaluation examples. Trial 4 and the starter were retrained with the same three new seeds.

| Refit | Starter RMSE ↓ | Selected RMSE ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.823852 | 0.726598 | +0.0972541 |
| 2 | 0.844916 | 0.718479 | +0.126437 |
| 3 | 0.860762 | 0.705475 | +0.155287 |
| **Mean** | 0.843177 | 0.716851 | **+0.126326** |

Model size changed from 385 to 337 elements (12.5% saved). The quality gate passed.

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 144 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test RMSE ↓ |
|---|---|---:|---:|
| Starter | view=stack · block=dense · skip=none · activation=silu · width=24 | 385 | 0.843929 |
| Reference | view=precision · block=dense · skip=none · activation=silu · width=8 | 113 | 0.689194 |
| Control | Trial 4 | 337 | 0.729583 |

These scores come from a private pack drawn after the held-out result above. The control reached **18%** of the reference gain.

[Model and data code](../../../plateau_structured.py) · [All trials](../../../results/search.jsonl#L91) · [Refits](../../../results/refits.jsonl#L91)

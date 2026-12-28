# Can a bag-level regressor learn the fraction of high digits?

[Instinct](../../../README.md) › [Plateau](../../README.md) › Set models · quality · `plateau.sets.digit-share`

## Experiment

Eight unordered 8 by 8 scans form one document. Predict the fraction showing a digit from five through nine. Each row contains one flattened scan. Only the bag fraction is supervised. Keep the prediction invariant to scan order.

**Objective** · Minimize RMSE.

**Data** · UCI Optical Recognition of Handwritten Digits via scikit-learn. Scans split 999/399/399 by stratified row before constructing bags. Contrast and read noise are simulated.

**Held-out workload** · Held-out scans have lower contrast and uneven background illumination.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| view | `pixels` | `contrast`, `edges`, `profiles` |
| pool | `mean` | `moments`, `attention` |
| encoder | `single` | `stacked` |
| activation | `silu` | `tanh` |
| width | `24` | `16`, `8` |

## Resume a stalled search

This grid has 144 configurations. The last two trials in the optional four-trial history did not improve the incumbent. Of the 32 configurations [screened on validation](../../../PROTOCOL.md#plateau-starts), 4 untried choices beat the incumbent. These historical counts predate the [current scoring rules](../../../SCORING.md). Test whether your improvement survives retraining on new seeds.

`python -m benchmark.autoresearch start plateau.sets.digit-share .grove/digit-share.json --plateau`

Trial 2 is the incumbent. Four trials remain. Use `lock --pick N` to choose the final experiment explicitly.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | view=pixels · pool=mean · encoder=single · activation=silu · width=24 | 2,185 | 0.14764 | Yes |
| 2 | view=contrast · pool=attention · encoder=single · activation=silu · width=24 | 2,209 | 0.11417 | Yes |
| 3 | view=profiles · pool=attention · encoder=single · activation=tanh · width=24 | 1,057 | 0.167766 | Yes |
| 4 | view=profiles · pool=moments · encoder=single · activation=silu · width=24 | 1,609 | 0.169619 | Yes |

Run `python -m benchmark.autoresearch show plateau.sets.digit-share` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Equal savings favor better quality. Equal quality on quality tasks favors the smaller model.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | view=pixels · pool=mean · encoder=single · activation=silu · width=24 | 2,185 | 0.14764 | Yes |
| 2 | view=profiles · pool=attention · encoder=single · activation=tanh · width=24 | 1,057 | 0.167766 | Yes |
| 3 | view=profiles · pool=moments · encoder=single · activation=silu · width=24 | 1,609 | 0.169619 | Yes |
| **4** ✓ | view=contrast · pool=moments · encoder=single · activation=silu · width=24 | 2,761 | 0.0987352 | Yes |
| 5 | view=edges · pool=attention · encoder=stacked · activation=tanh · width=8 | 1,065 | 0.131042 | Yes |
| 6 | view=profiles · pool=moments · encoder=stacked · activation=tanh · width=16 | 1,089 | 0.168349 | Yes |
| 7 | view=pixels · pool=attention · encoder=single · activation=silu · width=16 | 1,345 | 0.160829 | Yes |
| 8 | view=pixels · pool=mean · encoder=single · activation=tanh · width=8 | 601 | 0.145646 | Yes |

## Held-out result

**Improved** · 768 evaluation examples. Trial 4 and the starter were retrained with the same three new seeds.

| Refit | Starter RMSE ↓ | Selected RMSE ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.170771 | 0.102891 | +0.0678794 |
| 2 | 0.167763 | 0.119978 | +0.0477856 |
| 3 | 0.140026 | 0.112813 | +0.0272134 |
| **Mean** | 0.15952 | 0.111894 | **+0.0476261** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 144 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test RMSE ↓ |
|---|---|---:|---:|
| Starter | view=pixels · pool=mean · encoder=single · activation=silu · width=24 | 2,185 | 0.168195 |
| Reference | view=contrast · pool=moments · encoder=single · activation=tanh · width=24 | 2,761 | 0.0940026 |
| Control | Trial 4 | 2,761 | 0.105781 |

These scores come from a private pack drawn after the held-out result above. The control reached **84%** of the reference gain.

[Model and data code](../../../plateau_structured.py) · [All trials](../../../results/search.jsonl#L83) · [Refits](../../../results/refits.jsonl#L83)

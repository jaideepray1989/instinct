# Can a neural model estimate collision risk for a cluster of vehicles?

[Instinct](../../../README.md) › [Plateau](../../README.md) › Set models · quality · `plateau.sets.clearance`

## Experiment

Each snapshot has eight unordered vehicles with planar coordinates, physical radius and speed. Estimate the worst safety margin after allowing for motion. Preserve permutation invariance. There are no vehicle IDs or pairwise labels.

**Objective** · Minimize RMSE.

**Data** · Simulated moving vehicles with noisy clearance measurements and speed-dependent buffer zones.

**Held-out workload** · The yard coordinate frame translates farther, and vehicle speeds increase.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| view | `vehicle` | `center`, `pair-axis`, `pair-distance` |
| pool | `mean` | `moments`, `attention` |
| encoder | `single` | `stacked` |
| activation | `silu` | `tanh` |
| width | `24` | `16`, `8` |

## Resume a stalled search

This grid has 144 configurations. The last two trials in the optional four-trial history did not improve the incumbent. Of the 32 configurations [screened on validation](../../../PROTOCOL.md#plateau-starts), 4 untried choices beat the incumbent. These historical counts predate the [current scoring rules](../../../SCORING.md). Test whether your improvement survives retraining on new seeds.

`python -m benchmark.autoresearch start plateau.sets.clearance .grove/clearance.json --plateau`

Trial 2 is the incumbent. Four trials remain. Use `lock --pick N` to choose the final experiment explicitly.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | view=vehicle · pool=mean · encoder=single · activation=silu · width=24 | 745 | 0.22249 | Yes |
| 2 | view=pair-axis · pool=attention · encoder=single · activation=silu · width=24 | 873 | 0.194443 | Yes |
| 3 | view=pair-axis · pool=mean · encoder=single · activation=silu · width=8 | 193 | 0.230324 | Yes |
| 4 | view=center · pool=mean · encoder=stacked · activation=silu · width=16 | 641 | 0.217434 | Yes |

Run `python -m benchmark.autoresearch show plateau.sets.clearance` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Equal savings favor better quality. Equal quality on quality tasks favors the smaller model.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | view=vehicle · pool=mean · encoder=single · activation=silu · width=24 | 745 | 0.22249 | Yes |
| 2 | view=pair-axis · pool=mean · encoder=single · activation=silu · width=8 | 193 | 0.230324 | Yes |
| 3 | view=center · pool=mean · encoder=stacked · activation=silu · width=16 | 641 | 0.217434 | Yes |
| **4** ✓ | view=pair-axis · pool=attention · encoder=stacked · activation=silu · width=16 | 745 | 0.198523 | Yes |
| 5 | view=pair-distance · pool=moments · encoder=stacked · activation=tanh · width=8 | 321 | 0.214799 | Yes |
| 6 | view=pair-axis · pool=moments · encoder=single · activation=tanh · width=24 | 1,425 | 0.202548 | Yes |
| 7 | view=pair-axis · pool=attention · encoder=stacked · activation=tanh · width=8 | 273 | 0.20045 | Yes |
| 8 | view=center · pool=attention · encoder=single · activation=tanh · width=8 | 129 | 0.227142 | Yes |

## Held-out result

**Improved** · 768 evaluation examples. Trial 4 and the starter were retrained with the same three new seeds.

| Refit | Starter RMSE ↓ | Selected RMSE ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.838359 | 0.331961 | +0.506397 |
| 2 | 0.506687 | 0.26351 | +0.243177 |
| 3 | 0.593198 | 0.305982 | +0.287215 |
| **Mean** | 0.646081 | 0.300485 | **+0.345596** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 144 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test RMSE ↓ |
|---|---|---:|---:|
| Starter | view=vehicle · pool=mean · encoder=single · activation=silu · width=24 | 745 | 0.773189 |
| Reference | view=pair-distance · pool=attention · encoder=stacked · activation=tanh · width=24 | 1,449 | 0.195778 |
| Control | Trial 4 | 745 | 0.303956 |

These scores come from a private pack drawn after the held-out result above. The control reached **81%** of the reference gain.

[Model and data code](../../../plateau_structured.py) · [All trials](../../../results/search.jsonl#L81) · [Refits](../../../results/refits.jsonl#L81)

# How much work remains when spare capacity expires?

[Instinct](../../../README.md) › [Plateau](../../README.md) › Time series · quality · `plateau.temporal.queue-depth`

## Experiment

Estimate a queue's final backlog in tens of jobs. The queue starts empty. Each of 24 rows contains arrivals and nominal service capacity in jobs. Idle service cannot be banked, and the realized service rate varies. No queue lengths are observed.

**Objective** · Minimize RMSE.

**Data** · Simulated arrivals in periodic bursts, fluctuating service capacity and service efficiency.

**Held-out workload** · Longer, higher-amplitude arrival bursts replace short, frequent peaks.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| view | `flows` | `imbalance`, `prefix`, `suffix` |
| kernel | `3` | `5` |
| readout | `mean` | `extrema`, `attention` |
| activation | `silu` | `tanh` |
| width | `24` | `16`, `8` |

## Resume a stalled search

This grid has 144 configurations. The last two trials in the optional four-trial history did not improve the incumbent. Of the 32 configurations [screened on validation](../../../PROTOCOL.md#plateau-starts), 4 untried choices beat the incumbent. These historical counts predate the [current scoring rules](../../../SCORING.md). Test whether your improvement survives retraining on new seeds.

`python -m benchmark.autoresearch start plateau.temporal.queue-depth .grove/queue-depth.json --plateau`

Trial 2 is the incumbent. Four trials remain. Use `lock --pick N` to choose the final experiment explicitly.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | view=flows · kernel=3 · readout=mean · activation=silu · width=24 | 2,617 | 0.24873 | Yes |
| 2 | view=suffix · kernel=5 · readout=attention · activation=tanh · width=24 | 2,785 | 0.151272 | Yes |
| 3 | view=suffix · kernel=3 · readout=mean · activation=silu · width=8 | 361 | 0.187104 | Yes |
| 4 | view=suffix · kernel=3 · readout=attention · activation=tanh · width=16 | 1,249 | 0.151617 | Yes |

Run `python -m benchmark.autoresearch show plateau.temporal.queue-depth` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Equal savings favor better quality. Equal quality on quality tasks favors the smaller model.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | view=flows · kernel=3 · readout=mean · activation=silu · width=24 | 2,617 | 0.24873 | Yes |
| 2 | view=suffix · kernel=3 · readout=mean · activation=silu · width=8 | 361 | 0.187104 | Yes |
| 3 | view=suffix · kernel=3 · readout=attention · activation=tanh · width=16 | 1,249 | 0.151617 | Yes |
| 4 | view=suffix · kernel=3 · readout=attention · activation=tanh · width=8 | 369 | 0.176564 | Yes |
| 5 | view=imbalance · kernel=3 · readout=extrema · activation=silu · width=24 | 3,193 | 0.268987 | Yes |
| **6** ✓ | view=prefix · kernel=5 · readout=extrema · activation=silu · width=24 | 3,337 | 0.144504 | Yes |
| 7 | view=imbalance · kernel=3 · readout=mean · activation=silu · width=24 | 2,617 | 0.195583 | Yes |
| 8 | view=suffix · kernel=5 · readout=attention · activation=tanh · width=16 | 1,345 | 0.153768 | Yes |

## Held-out result

**Improved** · 768 evaluation examples. Trial 6 and the starter were retrained with the same three new seeds.

| Refit | Starter RMSE ↓ | Selected RMSE ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.232401 | 0.137614 | +0.0947863 |
| 2 | 0.292811 | 0.168238 | +0.124573 |
| 3 | 0.26151 | 0.126481 | +0.135029 |
| **Mean** | 0.262241 | 0.144111 | **+0.11813** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 144 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test RMSE ↓ |
|---|---|---:|---:|
| Starter | view=flows · kernel=3 · readout=mean · activation=silu · width=24 | 2,617 | 0.244183 |
| Reference | view=suffix · kernel=3 · readout=extrema · activation=silu · width=24 | 3,193 | 0.11264 |
| Control | Trial 6 | 3,337 | 0.141633 |

These scores come from a private pack drawn after the held-out result above. The control reached **78%** of the reference gain.

[Model and data code](../../../plateau_structured.py) · [All trials](../../../results/search.jsonl#L94) · [Refits](../../../results/refits.jsonl#L94)

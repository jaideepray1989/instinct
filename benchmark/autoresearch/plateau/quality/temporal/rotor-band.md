# Which resonance band dominates the vibration trace?

[Instinct](../../../README.md) › [Plateau](../../README.md) › Time series · quality · `plateau.temporal.rotor-band`

## Experiment

A single accelerometer records 32 samples from a rotating shaft. Identify one of three resonance bands despite changes in zero point and interference from the drive. No speed, phase or calibration metadata is available.

**Objective** · Minimize log loss.

**Data** · Simulated noisy accelerometer traces with random phase, off-bin frequencies and a drive tone.

**Held-out workload** · New mountings introduce stronger slow drift and a wider range of sensor zero points.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| view | `wave` | `demean`, `increments`, `spectrum` |
| kernel | `3` | `5` |
| readout | `mean` | `extrema`, `attention` |
| activation | `silu` | `tanh` |
| width | `24` | `16`, `8` |

## Resume a stalled search

This grid has 144 configurations. The last two trials in the optional four-trial history did not improve the incumbent. Of the 32 configurations [screened on validation](../../../PROTOCOL.md#plateau-starts), 4 untried choices beat the incumbent. These historical counts predate the [current scoring rules](../../../SCORING.md). Test whether your improvement survives retraining on new seeds.

`python -m benchmark.autoresearch start plateau.temporal.rotor-band .grove/rotor-band.json --plateau`

Trial 2 is the incumbent. Four trials remain. Use `lock --pick N` to choose the final experiment explicitly.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | view=wave · kernel=3 · readout=mean · activation=silu · width=24 | 2,595 | 0.499579 | Yes |
| 2 | view=demean · kernel=5 · readout=extrema · activation=tanh · width=16 | 1,539 | 0.30313 | Yes |
| 3 | view=increments · kernel=3 · readout=attention · activation=tanh · width=24 | 2,619 | 0.321139 | Yes |
| 4 | view=increments · kernel=5 · readout=mean · activation=tanh · width=8 | 387 | 0.752026 | Yes |

Run `python -m benchmark.autoresearch show plateau.temporal.rotor-band` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Equal savings favor better quality. Equal quality on quality tasks favors the smaller model.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | view=wave · kernel=3 · readout=mean · activation=silu · width=24 | 2,595 | 0.499579 | Yes |
| 2 | view=increments · kernel=3 · readout=attention · activation=tanh · width=24 | 2,619 | 0.321139 | Yes |
| **3** ✓ | view=wave · kernel=5 · readout=attention · activation=silu · width=24 | 2,715 | 0.25271 | Yes |
| 4 | view=increments · kernel=5 · readout=attention · activation=tanh · width=24 | 2,715 | 0.256555 | Yes |
| 5 | view=increments · kernel=5 · readout=mean · activation=tanh · width=8 | 387 | 0.752026 | Yes |
| 6 | view=demean · kernel=5 · readout=attention · activation=silu · width=16 | 1,299 | 0.369517 | Yes |
| 7 | view=demean · kernel=3 · readout=extrema · activation=silu · width=16 | 1,475 | 0.415225 | Yes |
| 8 | view=wave · kernel=3 · readout=extrema · activation=tanh · width=8 | 419 | 0.655241 | Yes |

## Held-out result

**Improved** · 768 evaluation examples. Trial 3 and the starter were retrained with the same three new seeds.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 3.52135 | 0.57645 | +2.9449 |
| 2 | 1.79551 | 0.508795 | +1.28672 |
| 3 | 1.99747 | 0.565954 | +1.43152 |
| **Mean** | 2.43811 | 0.5504 | **+1.88771** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 144 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Log loss ↓ |
|---|---|---:|---:|
| Starter | view=wave · kernel=3 · readout=mean · activation=silu · width=24 | 2,595 | 3.58327 |
| Reference | view=demean · kernel=5 · readout=attention · activation=tanh · width=24 | 2,715 | 0.288801 |
| Control | Trial 3 | 2,715 | 1.01898 |

These scores come from a private pack drawn after the held-out result above. The control reached **78%** of the reference gain.

[Model and data code](../../../plateau_structured.py) · [All trials](../../../results/search.jsonl#L95) · [Refits](../../../results/refits.jsonl#L95)

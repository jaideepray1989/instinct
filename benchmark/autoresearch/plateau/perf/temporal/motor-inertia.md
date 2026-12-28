# Can a compact controller predict motor speed after a control hold?

[Instinct](../../../README.md) › [Plateau](../../README.md) › Time series · perf · `plateau.temporal.motor-inertia`

## Experiment

From 24 pairs of observed speed and command, predict speed three ticks ahead. The last command will be held constant. Motors differ in response time and friction. Only the observed trace is available to estimate both.

**Objective** · Minimize model elements. Mean RMSE may worsen by at most 5% relative against the paired starter.

**Data** · Simulated driven first-order dynamics with nonlinear drag, command steps and measurement noise.

**Held-out workload** · Longer intervals between commands and a larger fraction of slow motors.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| view | `absolute` | `relative`, `tracking-error`, `velocity` |
| kernel | `3` | `5` |
| readout | `mean` | `extrema`, `attention` |
| activation | `silu` | `tanh` |
| width | `24` | `16`, `8` |

## Resume a stalled search

This grid has 144 configurations. The last two trials in the optional four-trial history did not improve the incumbent. Of the 32 configurations [screened on validation](../../../PROTOCOL.md#plateau-starts), 4 untried choices beat the incumbent. These historical counts predate the [current scoring rules](../../../SCORING.md). Test whether your improvement survives retraining on new seeds.

`python -m benchmark.autoresearch start plateau.temporal.motor-inertia .grove/motor-inertia.json --plateau`

Trial 2 is the incumbent. Four trials remain. Use `lock --pick N` to choose the final experiment explicitly.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | view=absolute · kernel=3 · readout=mean · activation=silu · width=24 | 2,617 | 0.248894 | Yes |
| 2 | view=relative · kernel=3 · readout=extrema · activation=tanh · width=8 | 425 | 0.109642 | Yes |
| 3 | view=velocity · kernel=3 · readout=extrema · activation=silu · width=24 | 3,193 | 0.0930665 | Yes |
| 4 | view=tracking-error · kernel=3 · readout=mean · activation=silu · width=16 | 1,233 | 0.375247 | No |

Run `python -m benchmark.autoresearch show plateau.temporal.motor-inertia` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Equal savings favor better quality. Equal quality on quality tasks favors the smaller model.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | view=absolute · kernel=3 · readout=mean · activation=silu · width=24 | 2,617 | 0.248894 | Yes |
| 2 | view=velocity · kernel=3 · readout=extrema · activation=silu · width=24 | 3,193 | 0.0930665 | Yes |
| **3** ✓ | view=relative · kernel=5 · readout=attention · activation=tanh · width=8 | 417 | 0.168209 | Yes |
| 4 | view=tracking-error · kernel=3 · readout=mean · activation=silu · width=16 | 1,233 | 0.375247 | No |
| 5 | view=relative · kernel=3 · readout=extrema · activation=tanh · width=8 | 425 | 0.109642 | Yes |
| 6 | view=velocity · kernel=5 · readout=attention · activation=tanh · width=16 | 1,345 | 0.112114 | Yes |
| 7 | view=absolute · kernel=3 · readout=mean · activation=tanh · width=24 | 2,617 | 0.449955 | No |
| 8 | view=tracking-error · kernel=5 · readout=attention · activation=silu · width=16 | 1,345 | 0.176894 | Yes |

## Held-out result

**Improved** · 768 evaluation examples. Trial 3 and the starter were retrained with the same three new seeds.

| Refit | Starter RMSE ↓ | Selected RMSE ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.241598 | 0.213338 | +0.0282604 |
| 2 | 0.227798 | 0.214533 | +0.0132653 |
| 3 | 0.210224 | 0.138139 | +0.072085 |
| **Mean** | 0.22654 | 0.18867 | **+0.0378702** |

Model size changed from 2,617 to 417 elements (84.1% saved). The quality gate passed.

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 144 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test RMSE ↓ |
|---|---|---:|---:|
| Starter | view=absolute · kernel=3 · readout=mean · activation=silu · width=24 | 2,617 | 0.25835 |
| Reference | view=velocity · kernel=3 · readout=mean · activation=silu · width=8 | 361 | 0.214019 |
| Control | Trial 3 | 417 | 0.164435 |

These scores come from a private pack drawn after the held-out result above. The control reached **98%** of the reference gain.

[Model and data code](../../../plateau_structured.py) · [All trials](../../../results/search.jsonl#L93) · [Refits](../../../results/refits.jsonl#L93)

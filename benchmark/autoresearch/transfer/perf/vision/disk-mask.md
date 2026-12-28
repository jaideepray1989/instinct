# How compact can a model be when filling larger circular outlines?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Computer vision · perf · `transfer.vision.disk-mask`

## Experiment

An inspection camera captures the noisy outline of a circular part. Predict a soft foreground mask for the entire disk, including its interior. Choose channel width, activation and dilation in a fully convolutional network at native resolution.

**Objective** · Minimize model elements. Mean RMSE may worsen by at most 5% relative against the paired starter.

**Data** · Simulated 12×12 circular outlines with continuous centers and pixelwise filled-disk targets.

**Held-out workload** · Test parts have larger radii and wider empty interiors than those seen in development.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| width | `16` | `12`, `8` |
| activation | `relu` | `silu` |
| dilation | `1` | `2` |

Run `python -m benchmark.autoresearch show transfer.vision.disk-mask` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| **1** ✓ | width=16 · activation=relu · dilation=1 | 2,497 | 0.126682 | Yes |
| 2 | width=8 · activation=silu · dilation=2 | 673 | 0.146699 | No |
| 3 | width=8 · activation=relu · dilation=1 | 673 | 0.137376 | No |
| 4 | width=8 · activation=silu · dilation=1 | 673 | 0.153497 | No |
| 5 | width=16 · activation=relu · dilation=2 | 2,497 | 0.170239 | No |
| 6 | width=12 · activation=silu · dilation=2 | 1,441 | 0.134606 | No |
| 7 | width=16 · activation=silu · dilation=2 | 2,497 | 0.151361 | No |
| 8 | width=8 · activation=relu · dilation=2 | 673 | 0.13423 | No |

## Held-out result

**Starter retained** · 448 evaluation examples. The unchanged starter is the selected model, so each fit is reused.

| Refit | Starter RMSE ↓ | Selected RMSE ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.441694 | 0.441694 | +0 |
| 2 | 0.440939 | 0.440939 | +0 |
| 3 | 0.446111 | 0.446111 | +0 |
| **Mean** | 0.442915 | 0.442915 | **+0** |

Model size changed from 2,497 to 2,497 elements (0.0% saved). The quality gate passed.

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 12 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test RMSE ↓ |
|---|---|---:|---:|
| Starter | width=16 · activation=relu · dilation=1 | 2,497 | 0.447379 |
| Reference | width=12 · activation=relu · dilation=1 | 1,441 | 0.458802 |
| Control | Trial 1 | 2,497 | 0.447379 |

These scores come from a private pack drawn after the held-out result above. The control reached **0%** of the reference gain.

[Model and data code](../../../vision.py) · [All trials](../../../results/search.jsonl#L62) · [Refits](../../../results/refits.jsonl#L62)

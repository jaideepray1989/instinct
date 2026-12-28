# How can a particle counter generalize to denser fields?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Computer vision · quality · `transfer.vision.particle-count`

## Experiment

Count bright particles in noisy 12×12 microscopy frames. Only the frame count is supervised. A CNN reduces local responses to one vector before linear regression. Choose its depth, activation and spatial reduction.

**Objective** · Minimize RMSE.

**Data** · Simulated intensity fields with jittered point sources on distinct grid sites.

**Held-out workload** · Test frames contain more particles than any training or validation frame.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| pool | `max` | `mean` |
| depth | `1` | `2` |
| activation | `relu` | `silu` |

Run `python -m benchmark.autoresearch show transfer.vision.particle-count` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | pool=max · depth=1 · activation=relu | 89 | 1.30609 | Yes |
| 2 | pool=mean · depth=1 · activation=silu | 89 | 1.34337 | Yes |
| **3** ✓ | pool=mean · depth=2 · activation=relu | 673 | 0.274606 | Yes |
| 4 | pool=max · depth=1 · activation=silu | 89 | 1.30632 | Yes |
| 5 | pool=mean · depth=1 · activation=relu | 89 | 1.24455 | Yes |
| 6 | pool=mean · depth=2 · activation=silu | 673 | 0.448855 | Yes |
| 7 | pool=max · depth=2 · activation=relu | 673 | 0.955254 | Yes |
| 8 | pool=max · depth=2 · activation=silu | 673 | 0.994731 | Yes |

## Held-out result

**Improved** · 448 evaluation examples. Trial 3 and the starter were retrained with the same three new seeds.

| Refit | Starter RMSE ↓ | Selected RMSE ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 3.78679 | 0.764327 | +3.02247 |
| 2 | 3.53285 | 0.764467 | +2.76838 |
| 3 | 3.70005 | 0.677511 | +3.02254 |
| **Mean** | 3.67323 | 0.735435 | **+2.9378** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 8 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test RMSE ↓ |
|---|---|---:|---:|
| Starter | pool=max · depth=1 · activation=relu | 89 | 3.78532 |
| Reference | pool=mean · depth=2 · activation=relu | 673 | 2.51222 |
| Control | Trial 3 | 673 | 2.51222 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../vision.py) · [All trials](../../../results/search.jsonl#L68) · [Refits](../../../results/refits.jsonl#L68)

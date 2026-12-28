# How should a digit MLP respond to a change in scanner exposure?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Computer vision · quality · `transfer.vision.exposure`

## Experiment

A fully connected reader classifies 8×8 grayscale digits. Each scan has its own unknown gain and offset plus light sensor noise. Choose the input normalization, activation and hidden width without access to calibration images.

**Objective** · Minimize log loss.

**Data** · UCI optical digits via scikit-learn load_digits, fixed stratified scan partitions. Simulated affine intensity response and Gaussian read noise.

**Held-out workload** · Test scans have lower gain and a brighter background than development scans.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| normalization | `none` | `center`, `standardize` |
| activation | `relu` | `gelu` |
| width | `32` | `16` |

Run `python -m benchmark.autoresearch show transfer.vision.exposure` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | normalization=none · activation=relu · width=32 | 2,410 | 0.420358 | Yes |
| **2** ✓ | normalization=standardize · activation=relu · width=32 | 2,410 | 0.187417 | Yes |
| 3 | normalization=center · activation=relu · width=16 | 1,210 | 0.599033 | Yes |
| 4 | normalization=standardize · activation=gelu · width=16 | 1,210 | 0.269442 | Yes |
| 5 | normalization=center · activation=relu · width=32 | 2,410 | 0.314685 | Yes |
| 6 | normalization=center · activation=gelu · width=16 | 1,210 | 0.4049 | Yes |
| 7 | normalization=none · activation=relu · width=16 | 1,210 | 0.721857 | Yes |
| 8 | normalization=standardize · activation=relu · width=16 | 1,210 | 0.339328 | Yes |

## Held-out result

**Improved** · 399 evaluation examples. Trial 2 and the starter were retrained with the same three new seeds.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 1.38179 | 0.182853 | +1.19894 |
| 2 | 1.14436 | 0.189062 | +0.955295 |
| 3 | 1.19525 | 0.181031 | +1.01422 |
| **Mean** | 1.24046 | 0.184315 | **+1.05615** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 12 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Log loss ↓ |
|---|---|---:|---:|
| Starter | normalization=none · activation=relu · width=32 | 2,410 | 1.19954 |
| Reference | normalization=standardize · activation=gelu · width=32 | 2,410 | 0.211766 |
| Control | Trial 2 | 2,410 | 0.224666 |

These scores come from a private pack drawn after the held-out result above. The control reached **99%** of the reference gain.

[Model and data code](../../../vision.py) · [All trials](../../../results/search.jsonl#L63) · [Refits](../../../results/refits.jsonl#L63)

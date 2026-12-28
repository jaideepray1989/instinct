# Which spatial context helps fill wider sensor gaps?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Computer vision · quality · `transfer.vision.sensor-gap`

## Experiment

A digit sensor loses a strip of rows or columns. Missing pixels read zero, and the sensor supplies a validity mask. Choose whether the CNN sees the mask, how far it looks for context and its width. Copy observed pixels exactly and score the whole image.

**Objective** · Minimize RMSE.

**Data** · UCI optical digits via scikit-learn load_digits, fixed stratified scan partitions. Randomly remove a horizontal or vertical strip inside the scan.

**Held-out workload** · The missing strip widens at test time. Its location and orientation remain unknown in advance.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| mask | `implicit` | `explicit` |
| dilation | `1` | `2` |
| width | `8` | `16` |

Run `python -m benchmark.autoresearch show transfer.vision.sensor-gap` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | mask=implicit · dilation=1 · width=8 | 673 | 0.0948249 | Yes |
| 2 | mask=explicit · dilation=1 · width=8 | 745 | 0.0874878 | Yes |
| 3 | mask=implicit · dilation=1 · width=16 | 2,497 | 0.0796558 | Yes |
| 4 | mask=implicit · dilation=2 · width=8 | 673 | 0.0956381 | Yes |
| 5 | mask=explicit · dilation=2 · width=16 | 2,641 | 0.0859628 | Yes |
| 6 | mask=explicit · dilation=1 · width=16 | 2,641 | 0.0819891 | Yes |
| **7** ✓ | mask=implicit · dilation=2 · width=16 | 2,497 | 0.0774116 | Yes |
| 8 | mask=explicit · dilation=2 · width=8 | 745 | 0.0907194 | Yes |

## Held-out result

**Improved** · 399 evaluation examples. Trial 7 and the starter were retrained with the same three new seeds.

| Refit | Starter RMSE ↓ | Selected RMSE ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.193455 | 0.165939 | +0.0275161 |
| 2 | 0.192672 | 0.168534 | +0.0241376 |
| 3 | 0.195723 | 0.170004 | +0.025719 |
| **Mean** | 0.19395 | 0.168159 | **+0.0257909** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 8 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test RMSE ↓ |
|---|---|---:|---:|
| Starter | mask=implicit · dilation=1 · width=8 | 673 | 0.199034 |
| Reference | mask=implicit · dilation=2 · width=16 | 2,497 | 0.175185 |
| Control | Trial 7 | 2,497 | 0.175185 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../vision.py) · [All trials](../../../results/search.jsonl#L70) · [Refits](../../../results/refits.jsonl#L70)

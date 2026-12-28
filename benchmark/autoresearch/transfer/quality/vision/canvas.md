# Can a digit reader handle shifts beyond the training crop?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Computer vision · quality · `transfer.vision.canvas`

## Experiment

An 8×8 digit appears near the middle of a 12×12 canvas. Choose how the CNN reduces resolution, handles boundaries and aggregates spatial features. Predict the digit without test-time alignment or cropping.

**Objective** · Maximize accuracy.

**Data** · UCI optical digits via scikit-learn load_digits, fixed stratified scan partitions. Place each intact scan on a blank canvas at a random offset.

**Held-out workload** · Test images reach the canvas boundary. Training and validation leave a margin.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| reduction | `stride` | `pool` |
| padding | `zeros` | `reflect` |
| readout | `flatten` | `quadrants` |

Run `python -m benchmark.autoresearch show transfer.vision.canvas` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Accuracy ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | reduction=stride · padding=zeros · readout=flatten | 7,018 | 0.721805 | Yes |
| **2** ✓ | reduction=pool · padding=reflect · readout=flatten | 7,018 | 0.76817 | Yes |
| 3 | reduction=pool · padding=reflect · readout=quadrants | 1,898 | 0.496241 | Yes |
| 4 | reduction=stride · padding=reflect · readout=quadrants | 1,898 | 0.467419 | Yes |
| 5 | reduction=pool · padding=zeros · readout=quadrants | 1,898 | 0.489975 | Yes |
| 6 | reduction=stride · padding=reflect · readout=flatten | 7,018 | 0.700501 | Yes |
| 7 | reduction=pool · padding=zeros · readout=flatten | 7,018 | 0.764411 | Yes |
| 8 | reduction=stride · padding=zeros · readout=quadrants | 1,898 | 0.45614 | Yes |

## Held-out result

**Improved** · 399 evaluation examples. Trial 2 and the starter were retrained with the same three new seeds.

| Refit | Starter Accuracy ↑ | Selected Accuracy ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.218045 | 0.185464 | -0.0325815 |
| 2 | 0.20802 | 0.260652 | +0.0526316 |
| 3 | 0.160401 | 0.190476 | +0.0300752 |
| **Mean** | 0.195489 | 0.212197 | **+0.0167084** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 8 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Accuracy ↑ |
|---|---|---:|---:|
| Starter | reduction=stride · padding=zeros · readout=flatten | 7,018 | 0.21721 |
| Reference | reduction=pool · padding=reflect · readout=flatten | 7,018 | 0.295739 |
| Control | Trial 2 | 7,018 | 0.295739 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../vision.py) · [All trials](../../../results/search.jsonl#L61) · [Refits](../../../results/refits.jsonl#L61)

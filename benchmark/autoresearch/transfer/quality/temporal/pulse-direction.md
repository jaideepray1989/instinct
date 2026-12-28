# How can a detector recognize a pulse regardless of when it arrives?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Time series · quality · `transfer.temporal.pulse-direction`

## Experiment

Classify the direction of a short bipolar pulse inside 32 noisy readings. Choose a receptive field and a temporal readout. The pulse location is unavailable.

**Objective** · Maximize accuracy.

**Data** · Simulated signed pulses with random strength and position in independent noise.

**Held-out workload** · Triggers occur nearer the beginning or end of the capture.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| kernel | `3` | `7` |
| pool | `flatten` | `mean`, `max`, `attention` |

Run `python -m benchmark.autoresearch show transfer.temporal.pulse-direction` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Accuracy ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | kernel=3 · pool=flatten | 1,262 | 0.798828 | Yes |
| 2 | kernel=7 · pool=mean | 566 | 0.964844 | Yes |
| 3 | kernel=3 · pool=max | 518 | 0.975586 | Yes |
| **4** ✓ | kernel=7 · pool=max | 566 | 0.982422 | Yes |
| 5 | kernel=3 · pool=attention | 531 | 0.734375 | Yes |
| 6 | kernel=3 · pool=mean | 518 | 0.741211 | Yes |
| 7 | kernel=7 · pool=flatten | 1,310 | 0.898438 | Yes |
| 8 | kernel=7 · pool=attention | 579 | 0.953125 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 4 and the starter were retrained with the same three new seeds.

| Refit | Starter Accuracy ↑ | Selected Accuracy ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.0917969 | 0.980469 | +0.888672 |
| 2 | 0.107422 | 0.982422 | +0.875 |
| 3 | 0.101562 | 0.984375 | +0.882812 |
| **Mean** | 0.10026 | 0.982422 | **+0.882161** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 8 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Accuracy ↑ |
|---|---|---:|---:|
| Starter | kernel=3 · pool=flatten | 1,262 | 0.101562 |
| Reference | kernel=7 · pool=max | 566 | 0.980469 |
| Control | Trial 4 | 566 | 0.980469 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../structured.py) · [All trials](../../../results/search.jsonl#L58) · [Refits](../../../results/refits.jsonl#L58)

# How can a camera localize a light beyond the central calibration area?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Computer vision · quality · `transfer.vision.beacon`

## Experiment

Estimate the two continuous coordinates of a single bright spot on a noisy 10×10 sensor. Choose how a CNN sees position, its receptive field and whether to predict coordinates directly or read them from a learned heatmap. Each axis spans −1 to 1.

**Objective** · Minimize RMSE.

**Data** · Simulated Gaussian light source with random width, brightness and read noise.

**Held-out workload** · The test source moves into an outer band absent from the central development region.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| coordinates | `none` | `xy` |
| kernel | `3` | `1` |
| head | `linear` | `heatmap` |

Run `python -m benchmark.autoresearch show transfer.vision.beacon` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | coordinates=none · kernel=3 · head=linear | 491 | 0.0869561 | Yes |
| 2 | coordinates=xy · kernel=1 · head=linear | 443 | 0.112701 | Yes |
| 3 | coordinates=xy · kernel=3 · head=heatmap | 433 | 0.0514992 | Yes |
| 4 | coordinates=xy · kernel=1 · head=heatmap | 241 | 0.26051 | Yes |
| **5** ✓ | coordinates=none · kernel=3 · head=heatmap | 289 | 0.0512251 | Yes |
| 6 | coordinates=xy · kernel=3 · head=linear | 635 | 0.095149 | Yes |
| 7 | coordinates=none · kernel=1 · head=linear | 427 | 0.0927984 | Yes |
| 8 | coordinates=none · kernel=1 · head=heatmap | 225 | 0.205955 | Yes |

## Held-out result

**Improved** · 448 evaluation examples. Trial 5 and the starter were retrained with the same three new seeds.

| Refit | Starter RMSE ↓ | Selected RMSE ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.316196 | 0.121388 | +0.194808 |
| 2 | 0.334052 | 0.0783292 | +0.255723 |
| 3 | 0.319774 | 0.104567 | +0.215207 |
| **Mean** | 0.323341 | 0.101428 | **+0.221913** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 8 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test RMSE ↓ |
|---|---|---:|---:|
| Starter | coordinates=none · kernel=3 · head=linear | 491 | 0.3424 |
| Reference | coordinates=none · kernel=3 · head=heatmap | 289 | 0.106934 |
| Control | Trial 5 | 289 | 0.106934 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../vision.py) · [All trials](../../../results/search.jsonl#L60) · [Refits](../../../results/refits.jsonl#L60)

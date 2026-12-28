# Can a reader compare markers on different scan lines?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Computer vision · quality · `transfer.vision.marker-order`

## Experiment

Each of two image channels shows one bright marker. Predict whether the first marker is left of the second. Choose how to encode the two channels, retain spatial detail and combine their descriptors. No coordinate annotations are available.

**Objective** · Maximize accuracy.

**Data** · Simulated marker pairs with distinct columns, independent intensities and read noise.

**Held-out workload** · Markers share a row during development and occupy different rows during testing.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| weights | `shared` | `separate` |
| readout | `flatten` | `columns` |
| comparison | `concatenate` | `difference` |

Run `python -m benchmark.autoresearch show transfer.vision.marker-order` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Accuracy ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | weights=shared · readout=flatten · comparison=concatenate | 12,890 | 0.714286 | Yes |
| 2 | weights=shared · readout=flatten · comparison=difference | 6,490 | 0.939732 | Yes |
| 3 | weights=separate · readout=flatten · comparison=difference | 6,530 | 0.725446 | Yes |
| 4 | weights=shared · readout=columns · comparison=difference | 730 | 0.939732 | Yes |
| 5 | weights=shared · readout=columns · comparison=concatenate | 1,370 | 0.922991 | Yes |
| 6 | weights=separate · readout=columns · comparison=concatenate | 1,410 | 0.940848 | Yes |
| **7** ✓ | weights=separate · readout=flatten · comparison=concatenate | 12,930 | 0.950893 | Yes |
| 8 | weights=separate · readout=columns · comparison=difference | 770 | 0.927455 | Yes |

## Held-out result

**Improved** · 448 evaluation examples. Trial 7 and the starter were retrained with the same three new seeds.

| Refit | Starter Accuracy ↑ | Selected Accuracy ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.948661 | 0.939732 | -0.00892857 |
| 2 | 0.955357 | 0.948661 | -0.00669643 |
| 3 | 0.901786 | 0.926339 | +0.0245536 |
| **Mean** | 0.935268 | 0.938244 | **+0.00297619** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 8 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Accuracy ↑ |
|---|---|---:|---:|
| Starter | weights=shared · readout=flatten · comparison=concatenate | 12,890 | 0.951637 |
| Reference | weights=separate · readout=flatten · comparison=concatenate | 12,930 | 0.952381 |
| Control | Trial 7 | 12,930 | 0.952381 |

These scores come from a private pack drawn after the held-out result above. The reference has no practical gain on this test set, so no share is reported.

[Model and data code](../../../vision.py) · [All trials](../../../results/search.jsonl#L67) · [Refits](../../../results/refits.jsonl#L67)

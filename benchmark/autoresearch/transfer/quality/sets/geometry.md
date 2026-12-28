# How can a point-cloud classifier identify elongated shapes in a new frame?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Set models · quality · `transfer.sets.geometry`

## Experiment

A camera returns 24 unordered planar detections from one object. Distinguish round from elongated point clouds despite variation in position and orientation. The camera supplies neither the center nor the viewing angle.

**Objective** · Maximize accuracy.

**Data** · Simulated rotated elliptical and isotropic Gaussian clouds of comparable overall size.

**Held-out workload** · The camera origin changes and the long axes cover unfamiliar orientations.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| coordinates | `raw` | `centered`, `radius`, `quadratic` |
| summary | `mean` | `extrema` |

Run `python -m benchmark.autoresearch show transfer.sets.geometry` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Accuracy ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | coordinates=raw · summary=mean | 354 | 0.893555 | Yes |
| 2 | coordinates=centered · summary=extrema | 610 | 0.967773 | Yes |
| **3** ✓ | coordinates=quadratic · summary=extrema | 658 | 0.993164 | Yes |
| 4 | coordinates=centered · summary=mean | 354 | 0.969727 | Yes |
| 5 | coordinates=radius · summary=mean | 338 | 0.673828 | Yes |
| 6 | coordinates=radius · summary=extrema | 594 | 0.641602 | Yes |
| 7 | coordinates=quadratic · summary=mean | 402 | 0.97168 | Yes |
| 8 | coordinates=raw · summary=extrema | 610 | 0.970703 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 3 and the starter were retrained with the same three new seeds.

| Refit | Starter Accuracy ↑ | Selected Accuracy ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.423828 | 0.501953 | +0.078125 |
| 2 | 0.417969 | 0.496094 | +0.078125 |
| 3 | 0.421875 | 0.503906 | +0.0820312 |
| **Mean** | 0.421224 | 0.500651 | **+0.0794271** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 8 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Accuracy ↑ |
|---|---|---:|---:|
| Starter | coordinates=raw · summary=mean | 354 | 0.425781 |
| Reference | coordinates=quadratic · summary=extrema | 658 | 0.449219 |
| Control | Trial 3 | 658 | 0.449219 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../structured.py) · [All trials](../../../results/search.jsonl#L38) · [Refits](../../../results/refits.jsonl#L38)

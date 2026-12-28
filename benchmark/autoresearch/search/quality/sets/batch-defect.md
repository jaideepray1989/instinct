# Which pooling rule can flag a single bad part in an unordered batch?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Set models · quality · `search.sets.batch-defect`

## Experiment

A batch contains twelve pieces with four inspection readings each. Only the batch has a pass or fail label. Learn a permutation-invariant detector and decide where to combine evidence from different parts.

**Objective** · Maximize accuracy.

**Data** · Simulated inspections. Half the batches in expectation contain one jointly shifted part.

**Held-out workload** · Public test batches sampled independently under the same inspection conditions.

Each fit uses 384 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| pool | `mean` | `max`, `attention`, `logmeanexp` |
| projection | `shallow` | `deep` |

Run `python -m benchmark.autoresearch show search.sets.batch-defect` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Accuracy ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | pool=mean · projection=shallow | 310 | 0.924805 | Yes |
| 2 | pool=attention · projection=deep | 599 | 0.962891 | Yes |
| 3 | pool=logmeanexp · projection=deep | 582 | 0.96582 | Yes |
| 4 | pool=mean · projection=deep | 582 | 0.96582 | Yes |
| 5 | pool=logmeanexp · projection=shallow | 310 | 0.964844 | Yes |
| 6 | pool=max · projection=deep | 582 | 0.958984 | Yes |
| **7** ✓ | pool=attention · projection=shallow | 327 | 0.96875 | Yes |
| 8 | pool=max · projection=shallow | 310 | 0.958984 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 7 and the starter were retrained with the same three new seeds.

| Refit | Starter Accuracy ↑ | Selected Accuracy ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.931641 | 0.976562 | +0.0449219 |
| 2 | 0.923828 | 0.970703 | +0.046875 |
| 3 | 0.919922 | 0.966797 | +0.046875 |
| **Mean** | 0.92513 | 0.971354 | **+0.046224** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 8 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Accuracy ↑ |
|---|---|---:|---:|
| Starter | pool=mean · projection=shallow | 310 | 0.92513 |
| Reference | pool=attention · projection=shallow | 327 | 0.971354 |
| Control | Trial 7 | 327 | 0.971354 |

The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../search.py) · [All trials](../../../results/search.jsonl#L7) · [Refits](../../../results/refits.jsonl#L7)

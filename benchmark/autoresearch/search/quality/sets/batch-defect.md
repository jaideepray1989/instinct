# Which pooling rule can flag a single bad part in an unordered batch?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Set models · quality · `search.sets.batch-defect`

## Experiment

A batch contains twelve pieces with four inspection readings each. Only the batch has a pass or fail label. Learn a permutation-invariant detector and decide where to combine evidence from different parts.

**Objective** · Maximize accuracy.

**Data** · Simulated inspections. Half the batches in expectation contain one jointly shifted part.

**Held-out workload** · Public test batches sampled independently under the same inspection conditions.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| pool | `mean` | `max`, `attention`, `logmeanexp` |
| projection | `shallow` | `deep` |

Run `python -m benchmark.autoresearch show search.sets.batch-defect` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Accuracy ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | pool=mean · projection=shallow | 310 | 0.889648 | Yes |
| 2 | pool=attention · projection=deep | 599 | 0.952148 | Yes |
| **3** ✓ | pool=logmeanexp · projection=deep | 582 | 0.958984 | Yes |
| 4 | pool=mean · projection=deep | 582 | 0.949219 | Yes |
| 5 | pool=logmeanexp · projection=shallow | 310 | 0.951172 | Yes |
| 6 | pool=max · projection=deep | 582 | 0.953125 | Yes |
| 7 | pool=attention · projection=shallow | 327 | 0.952148 | Yes |
| 8 | pool=max · projection=shallow | 310 | 0.947266 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 3 and the starter were retrained with the same three new seeds.

| Refit | Starter Accuracy ↑ | Selected Accuracy ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.882812 | 0.964844 | +0.0820312 |
| 2 | 0.875 | 0.972656 | +0.0976562 |
| 3 | 0.865234 | 0.972656 | +0.107422 |
| **Mean** | 0.874349 | 0.970052 | **+0.0957031** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

[Model and data code](../../../structured.py) · [All trials](../../../results/search.jsonl#L7) · [Refits](../../../results/refits.jsonl#L7)

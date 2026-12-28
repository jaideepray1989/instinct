# How small can a digit CNN be while preserving accuracy?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Computer vision · perf · `search.vision.digit-pooling`

## Experiment

Read a centered 8×8 gray scan as one of ten digits. Choose channel width, the first downsampling operator and the number of spatial bins kept by the final classifier. Keep both convolutional stages. The grouped option doubles the channels of the second convolution and splits them into four groups.

**Objective** · Minimize model elements. Mean accuracy may worsen by at most 0.02 absolute against the paired starter.

**Data** · UCI optical digits via scikit-learn load_digits, fixed stratified scan partitions.

**Held-out workload** · Public held-out scans from the same population.

Each fit uses 384 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| width | `16` | `12`, `8` |
| pool | `max` | `mean` |
| bins | `4` | `2` |
| second | `full` | `grouped` |

Run `python -m benchmark.autoresearch show search.vision.digit-pooling` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Accuracy ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | width=16 · pool=max · bins=4 · second=full | 5,050 | 0.974937 | Yes |
| 2 | width=8 · pool=mean · bins=4 · second=grouped | 2,954 | 0.948622 | No |
| 3 | width=12 · pool=max · bins=2 · second=grouped | 1,762 | 0.932331 | No |
| 4 | width=12 · pool=max · bins=4 · second=full | 3,358 | 0.973684 | Yes |
| 5 | width=12 · pool=mean · bins=4 · second=full | 3,358 | 0.954887 | No |
| 6 | width=16 · pool=mean · bins=4 · second=full | 5,050 | 0.954887 | No |
| 7 | width=12 · pool=mean · bins=2 · second=full | 1,918 | 0.917293 | No |
| **8** ✓ | width=16 · pool=max · bins=2 · second=full | 3,130 | 0.95614 | Yes |

## Held-out result

**Quality gate failed** · 399 evaluation examples. Trial 8 and the starter were retrained with the same three new seeds.

| Refit | Starter Accuracy ↑ | Selected Accuracy ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.969925 | 0.93985 | -0.0300752 |
| 2 | 0.972431 | 0.954887 | -0.0175439 |
| 3 | 0.974937 | 0.93985 | -0.0350877 |
| **Mean** | 0.972431 | 0.944862 | **-0.0275689** |

Model size changed from 5,050 to 3,130 elements (38.0% saved). The quality gate failed.

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 24 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Accuracy ↑ |
|---|---|---:|---:|
| Starter | width=16 · pool=max · bins=4 · second=full | 5,050 | 0.972431 |
| Reference | width=8 · pool=max · bins=4 · second=full | 1,954 | 0.961571 |
| Control | Trial 8 | 3,130 | 0.944862 |

The control reached **0%** of the reference gain.

[Model and data code](../../../search.py) · [All trials](../../../results/search.jsonl#L17) · [Refits](../../../results/refits.jsonl#L17)

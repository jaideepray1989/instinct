# How small can a digit CNN be while preserving accuracy?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Computer vision · perf · `search.vision.digit-pooling`

## Experiment

Read a centered 8×8 gray scan as one of ten digits. Choose channel width, the first downsampling operator and the number of spatial bins kept by the final classifier. Keep both convolutional stages.

**Objective** · Minimize model elements. Mean accuracy may worsen by at most 0.02 absolute against the paired starter.

**Data** · UCI optical digits via scikit-learn load_digits, fixed stratified scan partitions.

**Held-out workload** · Public held-out scans from the same population.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| width | `16` | `12`, `8` |
| pool | `max` | `mean` |
| bins | `4` | `2` |

Run `python -m benchmark.autoresearch show search.vision.digit-pooling` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Accuracy ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | width=16 · pool=max · bins=4 | 5,050 | 0.937343 | Yes |
| 2 | width=8 · pool=mean · bins=2 | 994 | 0.75188 | No |
| 3 | width=12 · pool=mean · bins=4 | 3,358 | 0.909774 | No |
| **4** ✓ | width=12 · pool=max · bins=4 | 3,358 | 0.929825 | Yes |
| 5 | width=8 · pool=mean · bins=4 | 1,954 | 0.894737 | No |
| 6 | width=8 · pool=max · bins=4 | 1,954 | 0.917293 | No |
| 7 | width=12 · pool=mean · bins=2 | 1,918 | 0.765664 | No |
| 8 | width=16 · pool=max · bins=2 | 3,130 | 0.837093 | No |

## Held-out result

**Improved** · 399 evaluation examples. Trial 4 and the starter were retrained with the same three new seeds.

| Refit | Starter Accuracy ↑ | Selected Accuracy ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.942356 | 0.942356 | +0 |
| 2 | 0.914787 | 0.917293 | +0.00250627 |
| 3 | 0.947368 | 0.949875 | +0.00250627 |
| **Mean** | 0.934837 | 0.936508 | **+0.00167084** |

Model size changed from 5,050 to 3,358 elements (33.5% saved). The quality gate passed.

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

[Model and data code](../../../vision.py) · [All trials](../../../results/search.jsonl#L17) · [Refits](../../../results/refits.jsonl#L17)

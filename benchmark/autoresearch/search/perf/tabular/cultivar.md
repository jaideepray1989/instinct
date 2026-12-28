# How small can a wine classifier be with thirteen chemical measurements?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Tabular models · perf · `search.tabular.cultivar`

## Experiment

An instrument must classify samples into three cultivars from standardized assays. Choose the hidden width and whether to modulate each hidden unit with a learned input gate. Keep all thirteen measurements.

**Objective** · Minimize model elements. Mean accuracy may worsen by at most 0.02 absolute against the paired starter.

**Data** · scikit-learn Wine, 178 samples, stratified 60/20/20 split.

**Held-out workload** · Public test partition from the same collection.

Each fit uses 384 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| block | `dense` | `gated` |
| width | `24` | `12`, `6`, `3` |

Run `python -m benchmark.autoresearch show search.tabular.cultivar` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Accuracy ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | block=dense · width=24 | 411 | 0.972222 | Yes |
| **2** ✓ | block=dense · width=3 | 54 | 0.986111 | Yes |
| 3 | block=gated · width=6 | 189 | 0.986111 | Yes |
| 4 | block=gated · width=3 | 96 | 0.972222 | Yes |
| 5 | block=dense · width=12 | 207 | 0.972222 | Yes |
| 6 | block=gated · width=24 | 747 | 0.972222 | Yes |
| 7 | block=dense · width=6 | 105 | 0.972222 | Yes |
| 8 | block=gated · width=12 | 375 | 0.972222 | Yes |

## Held-out result

**Improved** · 36 evaluation examples. Trial 2 and the starter were retrained with the same three new seeds.

| Refit | Starter Accuracy ↑ | Selected Accuracy ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.972222 | 0.972222 | +0 |
| 2 | 0.972222 | 0.972222 | +0 |
| 3 | 0.972222 | 0.972222 | +0 |
| **Mean** | 0.972222 | 0.972222 | **+0** |

Model size changed from 411 to 54 elements (86.9% saved). The quality gate passed.

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 8 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Accuracy ↑ |
|---|---|---:|---:|
| Starter | block=dense · width=24 | 411 | 0.972222 |
| Reference | block=dense · width=3 | 54 | 0.972222 |
| Control | Trial 2 | 54 | 0.972222 |

The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../search.py) · [All trials](../../../results/search.jsonl#L14) · [Refits](../../../results/refits.jsonl#L14)

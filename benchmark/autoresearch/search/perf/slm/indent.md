# Can a compact head anticipate indentation changes?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Small language models · perf · `search.slm.indent`

## Experiment

Read the last 24 bytes of one nonempty line. Predict whether indentation decreases, holds or increases on the next nonempty line. All three classes have equal weight in the supplied sample.

**Objective** · Minimize model elements. Mean accuracy may worsen by at most 0.02 absolute against the paired starter.

**Data** · Python sources from 12 modules in scikit-learn 1.8.0. File lists are in language.py.

**Held-out workload** · Separate files from metrics, preprocessing, model selection and tree packages. Short prefixes can recur across files.

Each fit uses 384 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| mixer | `gru` | `conv`, `attention`, `ffn` |
| width | `32` | `16`, `12` |
| readout | `last` | `mean`, `gated` |

Run `python -m benchmark.autoresearch show search.slm.indent` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Accuracy ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | mixer=gru · width=32 · readout=last | 15,459 | 0.757087 | Yes |
| 2 | mixer=ffn · width=32 · readout=last | 13,315 | 0.680841 | No |
| **3** ✓ | mixer=ffn · width=12 · readout=gated | 4,048 | 0.743402 | Yes |
| 4 | mixer=gru · width=12 · readout=last | 4,359 | 0.726051 | No |
| 5 | mixer=attention · width=12 · readout=gated | 4,060 | 0.740469 | Yes |
| 6 | mixer=attention · width=32 · readout=mean | 13,347 | 0.74609 | Yes |
| 7 | mixer=conv · width=12 · readout=gated | 4,324 | 0.745601 | Yes |
| 8 | mixer=attention · width=16 · readout=last | 5,651 | 0.72825 | No |

## Held-out result

**Improved** · 2,046 evaluation examples. Trial 3 and the starter were retrained with the same three new seeds.

| Refit | Starter Accuracy ↑ | Selected Accuracy ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.727761 | 0.731183 | +0.00342131 |
| 2 | 0.729717 | 0.725318 | -0.00439883 |
| 3 | 0.742913 | 0.734604 | -0.0083089 |
| **Mean** | 0.733464 | 0.730368 | **-0.00309547** |

Model size changed from 15,459 to 4,048 elements (73.8% saved). The quality gate passed.

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 36 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Accuracy ↑ |
|---|---|---:|---:|
| Starter | mixer=gru · width=32 · readout=last | 15,459 | 0.733464 |
| Reference | mixer=ffn · width=12 · readout=gated | 4,048 | 0.730368 |
| Control | Trial 3 | 4,048 | 0.730368 |

The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../search.py) · [All trials](../../../results/search.jsonl#L10) · [Refits](../../../results/refits.jsonl#L10)

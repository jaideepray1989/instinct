# Can a compact head anticipate indentation changes?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Small language models · perf · `search.slm.indent`

## Experiment

Read the last 24 bytes of one nonempty line. Predict whether indentation decreases, holds or increases on the next nonempty line. All three classes have equal weight in the supplied sample.

**Objective** · Minimize model elements. Mean accuracy may worsen by at most 0.02 absolute against the paired starter.

**Data** · Python sources from 12 modules in scikit-learn 1.8.0. File lists are in language.py.

**Held-out workload** · Separate files from metrics, preprocessing, model selection and tree packages. Short prefixes can recur across files.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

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
| 1 | mixer=gru · width=32 · readout=last | 15,459 | 0.723607 | Yes |
| 2 | mixer=ffn · width=32 · readout=last | 13,315 | 0.632942 | No |
| 3 | mixer=ffn · width=12 · readout=gated | 4,048 | 0.650782 | No |
| 4 | mixer=gru · width=12 · readout=last | 4,359 | 0.699902 | No |
| 5 | mixer=attention · width=12 · readout=gated | 4,060 | 0.636852 | No |
| **6** ✓ | mixer=attention · width=32 · readout=mean | 13,347 | 0.708944 | Yes |
| 7 | mixer=conv · width=12 · readout=gated | 4,324 | 0.665934 | No |
| 8 | mixer=attention · width=16 · readout=last | 5,651 | 0.678886 | No |

## Held-out result

**Improved** · 2,046 evaluation examples. Trial 6 and the starter were retrained with the same three new seeds.

| Refit | Starter Accuracy ↑ | Selected Accuracy ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.686217 | 0.697458 | +0.0112414 |
| 2 | 0.733627 | 0.733138 | -0.000488759 |
| 3 | 0.723851 | 0.707234 | -0.0166178 |
| **Mean** | 0.714565 | 0.71261 | **-0.00195503** |

Model size changed from 15,459 to 13,347 elements (13.7% saved). The quality gate passed.

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

[Model and data code](../../../language.py) · [All trials](../../../results/search.jsonl#L9) · [Refits](../../../results/refits.jsonl#L9)

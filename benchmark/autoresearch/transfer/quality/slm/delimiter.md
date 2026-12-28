# Which representation predicts how an expression closes?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Small language models · quality · `transfer.slm.delimiter`

## Experiment

Given up to 24 bytes on this line before a closing delimiter, left padded with zeros, predict round, square or curly. Contexts end before the symbol. Each type contributes equally to the sample.

**Objective** · Maximize accuracy.

**Data** · Python sources from 12 modules in scikit-learn 1.8.0. File lists are in language.py.

**Held-out workload** · Separate files from metrics, preprocessing, model selection and tree packages. Short prefixes can recur across files.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| mixer | `gru` | `conv`, `attention`, `ffn` |
| width | `24` | `16`, `12` |
| readout | `last` | `mean`, `gated` |

Run `python -m benchmark.autoresearch show transfer.slm.delimiter` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Accuracy ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | mixer=gru · width=24 · readout=last | 10,443 | 0.741784 | Yes |
| 2 | mixer=attention · width=16 · readout=last | 5,651 | 0.676056 | Yes |
| 3 | mixer=ffn · width=16 · readout=mean | 5,635 | 0.826291 | Yes |
| 4 | mixer=attention · width=12 · readout=last | 4,047 | 0.711268 | Yes |
| 5 | mixer=attention · width=12 · readout=mean | 4,047 | 0.786385 | Yes |
| **6** ✓ | mixer=attention · width=24 · readout=gated | 9,268 | 0.875587 | Yes |
| 7 | mixer=conv · width=12 · readout=gated | 4,324 | 0.751174 | Yes |
| 8 | mixer=conv · width=12 · readout=mean | 4,311 | 0.746479 | Yes |

## Held-out result

**Improved** · 516 evaluation examples. Trial 6 and the starter were retrained with the same three new seeds.

| Refit | Starter Accuracy ↑ | Selected Accuracy ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.765504 | 0.850775 | +0.0852713 |
| 2 | 0.79845 | 0.79845 | +0 |
| 3 | 0.72093 | 0.846899 | +0.125969 |
| **Mean** | 0.761628 | 0.832041 | **+0.0704134** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 36 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Accuracy ↑ |
|---|---|---:|---:|
| Starter | mixer=gru · width=24 · readout=last | 10,443 | 0.721576 |
| Reference | mixer=ffn · width=24 · readout=gated | 9,244 | 0.819767 |
| Control | Trial 6 | 9,268 | 0.796512 |

These scores come from a private pack drawn after the held-out result above. The control reached **76%** of the reference gain.

[Model and data code](../../../language.py) · [All trials](../../../results/search.jsonl#L42) · [Refits](../../../results/refits.jsonl#L42)

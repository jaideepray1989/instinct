# How should a small decoder predict the next source byte?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Small language models · quality · `search.slm.byte`

## Experiment

Predict the next byte from the last 24 bytes of Python source, including comments and whitespace. Bytes above 127 share one symbol. Compare recurrent, convolutional and attention layers.

**Objective** · Minimize log loss.

**Data** · Python sources from 12 modules in scikit-learn 1.8.0. File lists are in language.py.

**Held-out workload** · Separate files from metrics, preprocessing, model selection and tree packages. Short prefixes can recur across files.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| mixer | `gru` | `conv`, `attention`, `ffn` |
| width | `24` | `16`, `12` |
| readout | `last` | `mean`, `gated` |

Run `python -m benchmark.autoresearch show search.slm.byte` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| **1** ✓ | mixer=gru · width=24 · readout=last | 13,593 | 2.66393 | Yes |
| 2 | mixer=attention · width=24 · readout=gated | 12,418 | 3.058 | Yes |
| 3 | mixer=gru · width=24 · readout=gated | 13,618 | 3.02879 | Yes |
| 4 | mixer=ffn · width=16 · readout=mean | 7,777 | 3.10539 | Yes |
| 5 | mixer=conv · width=12 · readout=last | 5,949 | 2.82854 | Yes |
| 6 | mixer=conv · width=16 · readout=mean | 8,273 | 3.07033 | Yes |
| 7 | mixer=ffn · width=12 · readout=last | 5,673 | 2.85896 | Yes |
| 8 | mixer=attention · width=16 · readout=mean | 7,793 | 3.15546 | Yes |

## Held-out result

**Starter retained** · 2,048 evaluation examples. The unchanged starter is the selected model, so each fit is reused.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 2.78729 | 2.78729 | +0 |
| 2 | 2.75403 | 2.75403 | +0 |
| 3 | 2.71325 | 2.71325 | +0 |
| **Mean** | 2.75153 | 2.75153 | **+0** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

[Model and data code](../../../language.py) · [All trials](../../../results/search.jsonl#L8) · [Refits](../../../results/refits.jsonl#L8)

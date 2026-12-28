# How should a small decoder predict the next source byte?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Small language models · quality · `search.slm.byte`

## Experiment

Predict the next byte from the last 24 bytes of Python source, including comments and whitespace. Bytes above 127 share one symbol. Compare recurrent, convolutional and attention layers. Widths range from 12 to 48.

**Objective** · Minimize log loss.

**Data** · Python sources from 12 modules in scikit-learn 1.8.0. File lists are in language.py.

**Held-out workload** · Separate files from metrics, preprocessing, model selection and tree packages. Short prefixes can recur across files.

Each fit uses 384 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| mixer | `gru` | `conv`, `attention`, `ffn` |
| width | `24` | `48`, `12` |
| readout | `last` | `mean`, `gated` |

Run `python -m benchmark.autoresearch show search.slm.byte` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| **1** ✓ | mixer=gru · width=24 · readout=last | 13,593 | 2.38207 | Yes |
| 2 | mixer=attention · width=24 · readout=gated | 12,418 | 2.64927 | Yes |
| 3 | mixer=gru · width=24 · readout=gated | 13,618 | 2.48904 | Yes |
| 4 | mixer=ffn · width=48 · readout=mean | 29,217 | 2.61609 | Yes |
| 5 | mixer=conv · width=12 · readout=last | 5,949 | 2.54691 | Yes |
| 6 | mixer=conv · width=48 · readout=mean | 33,777 | 2.50346 | Yes |
| 7 | mixer=ffn · width=12 · readout=last | 5,673 | 2.70395 | Yes |
| 8 | mixer=attention · width=48 · readout=mean | 29,265 | 2.60127 | Yes |

## Held-out result

**Starter retained** · 2,048 evaluation examples. The unchanged starter is the selected model, so each fit is reused.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 2.4785 | 2.4785 | +0 |
| 2 | 2.46769 | 2.46769 | +0 |
| 3 | 2.44677 | 2.44677 | +0 |
| **Mean** | 2.46432 | 2.46432 | **+0** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 36 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Log loss ↓ |
|---|---|---:|---:|
| Starter | mixer=gru · width=24 · readout=last | 13,593 | 2.46432 |
| Reference | mixer=gru · width=48 · readout=last | 33,969 | 2.34913 |
| Control | Trial 1 | 13,593 | 2.46432 |

The control reached **0%** of the reference gain.

[Model and data code](../../../search.py) · [All trials](../../../results/search.jsonl#L9) · [Refits](../../../results/refits.jsonl#L9)

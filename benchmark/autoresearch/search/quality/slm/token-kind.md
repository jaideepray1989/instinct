# What context predicts the next Python token category?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Small language models · quality · `search.slm.token-kind`

## Experiment

Given 24 observed token categories, predict the next category among name, keyword, literal, opening delimiter, closing delimiter and other operator. Preserve the coarse vocabulary and ignore comments.

**Objective** · Minimize log loss.

**Data** · Python sources from 12 modules in scikit-learn 1.8.0. File lists are in language.py.

**Held-out workload** · Separate files from metrics, preprocessing, model selection and tree packages. Short prefixes can recur across files.

Each fit uses 384 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| mixer | `gru` | `conv`, `attention`, `ffn` |
| width | `24` | `16`, `12` |
| readout | `last` | `mean`, `gated` |
| experts | `shared` | `mixture` |

Run `python -m benchmark.autoresearch show search.slm.token-kind` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| **1** ✓ | mixer=gru · width=24 · readout=last · experts=shared | 10,518 | 0.971012 | Yes |
| 2 | mixer=gru · width=12 · readout=mean · experts=mixture | 4,593 | 1.21105 | Yes |
| 3 | mixer=ffn · width=16 · readout=last · experts=shared | 5,686 | 1.14244 | Yes |
| 4 | mixer=conv · width=24 · readout=mean · experts=mixture | 10,797 | 1.01904 | Yes |
| 5 | mixer=ffn · width=24 · readout=mean · experts=shared | 9,294 | 1.10868 | Yes |
| 6 | mixer=attention · width=12 · readout=last · experts=mixture | 4,281 | 1.07791 | Yes |
| 7 | mixer=conv · width=16 · readout=mean · experts=mixture | 6,437 | 1.04836 | Yes |
| 8 | mixer=conv · width=24 · readout=mean · experts=shared | 10,422 | 1.01266 | Yes |

## Held-out result

**Starter retained** · 2,048 evaluation examples. The unchanged starter is the selected model, so each fit is reused.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.929621 | 0.929621 | +0 |
| 2 | 0.932231 | 0.932231 | +0 |
| 3 | 0.959332 | 0.959332 | +0 |
| **Mean** | 0.940395 | 0.940395 | **+0** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 72 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Log loss ↓ |
|---|---|---:|---:|
| Starter | mixer=gru · width=24 · readout=last · experts=shared | 10,518 | 0.940395 |
| Reference | mixer=gru · width=24 · readout=last · experts=mixture | 10,893 | 0.924888 |
| Control | Trial 1 | 10,518 | 0.940395 |

The control reached **0%** of the reference gain.

[Model and data code](../../../search.py) · [All trials](../../../results/search.jsonl#L13) · [Refits](../../../results/refits.jsonl#L13)

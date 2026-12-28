# Can a small decoder transfer identifier morphology across packages?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Small language models · quality · `transfer.slm.suffix`

## Experiment

Predict the next lowercase letter within an identifier after observing at least three characters. Encode only its prefix, truncated on the left to 24 bytes and padded on the left with zeros.

**Objective** · Minimize log loss.

**Data** · Python sources from 12 modules in scikit-learn 1.8.0. File lists are in language.py.

**Held-out workload** · Separate files from metrics, preprocessing, model selection and tree packages. Short prefixes can recur across files.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| mixer | `gru` | `conv`, `attention`, `ffn` |
| width | `24` | `16`, `12` |
| readout | `last` | `mean`, `gated` |

Run `python -m benchmark.autoresearch show transfer.slm.suffix` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | mixer=gru · width=24 · readout=last | 11,018 | 2.18835 | Yes |
| **2** ✓ | mixer=conv · width=24 · readout=last | 10,922 | 2.05201 | Yes |
| 3 | mixer=attention · width=24 · readout=last | 9,818 | 2.42027 | Yes |
| 4 | mixer=conv · width=16 · readout=mean | 6,522 | 2.77472 | Yes |
| 5 | mixer=gru · width=12 · readout=gated | 4,671 | 2.84045 | Yes |
| 6 | mixer=ffn · width=24 · readout=mean | 9,794 | 2.77684 | Yes |
| 7 | mixer=gru · width=16 · readout=mean | 6,586 | 2.83655 | Yes |
| 8 | mixer=ffn · width=24 · readout=last | 9,794 | 2.40753 | Yes |

## Held-out result

**Improved** · 2,048 evaluation examples. Trial 2 and the starter were retrained with the same three new seeds.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 2.2864 | 2.18792 | +0.0984745 |
| 2 | 2.3405 | 2.28464 | +0.0558591 |
| 3 | 2.29154 | 2.24044 | +0.0510986 |
| **Mean** | 2.30615 | 2.23767 | **+0.0684774** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 36 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Log loss ↓ |
|---|---|---:|---:|
| Starter | mixer=gru · width=24 · readout=last | 11,018 | 2.30325 |
| Reference | mixer=conv · width=24 · readout=last | 10,922 | 2.23346 |
| Control | Trial 2 | 10,922 | 2.23346 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../language.py) · [All trials](../../../results/search.jsonl#L51) · [Refits](../../../results/refits.jsonl#L51)

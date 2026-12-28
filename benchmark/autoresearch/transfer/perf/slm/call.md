# Can local syntax distinguish a call from a bare reference?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Small language models · perf · `transfer.slm.call`

## Experiment

At the end of a non-keyword identifier, predict whether the next significant token is an opening parenthesis. Use up to 24 bytes of this line through the name, left padded with zeros. The sample balances the two classes.

**Objective** · Minimize model elements. Mean accuracy may worsen by at most 0.02 absolute against the paired starter.

**Data** · Python sources from 12 modules in scikit-learn 1.8.0. File lists are in language.py.

**Held-out workload** · Separate files from metrics, preprocessing, model selection and tree packages. Short prefixes can recur across files.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| mixer | `gru` | `conv`, `attention`, `ffn` |
| width | `32` | `16`, `12` |
| readout | `last` | `mean`, `gated` |

Run `python -m benchmark.autoresearch show transfer.slm.call` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Accuracy ↑ | Eligible |
|---:|---|---:|---:|---|
| **1** ✓ | mixer=gru · width=32 · readout=last | 15,426 | 0.802176 | Yes |
| 2 | mixer=ffn · width=16 · readout=gated | 5,635 | 0.702567 | No |
| 3 | mixer=attention · width=12 · readout=mean | 4,034 | 0.692243 | No |
| 4 | mixer=conv · width=12 · readout=mean | 4,298 | 0.72154 | No |
| 5 | mixer=conv · width=16 · readout=mean | 6,114 | 0.734096 | No |
| 6 | mixer=attention · width=32 · readout=gated | 13,347 | 0.719029 | No |
| 7 | mixer=ffn · width=32 · readout=mean | 13,282 | 0.688337 | No |
| 8 | mixer=ffn · width=32 · readout=gated | 13,315 | 0.714007 | No |

## Held-out result

**Starter retained** · 2,048 evaluation examples. The unchanged starter is the selected model, so each fit is reused.

| Refit | Starter Accuracy ↑ | Selected Accuracy ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.811523 | 0.811523 | +0 |
| 2 | 0.810059 | 0.810059 | +0 |
| 3 | 0.780273 | 0.780273 | +0 |
| **Mean** | 0.800618 | 0.800618 | **+0** |

Model size changed from 15,426 to 15,426 elements (0.0% saved). The quality gate passed.

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 36 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Accuracy ↑ |
|---|---|---:|---:|
| Starter | mixer=gru · width=32 · readout=last | 15,426 | 0.807129 |
| Reference | mixer=conv · width=32 · readout=mean | 15,298 | 0.803548 |
| Control | Trial 1 | 15,426 | 0.807129 |

These scores come from a private pack drawn after the held-out result above. The reference has no practical gain on this test set, so no share is reported.

[Model and data code](../../../language.py) · [All trials](../../../results/search.jsonl#L40) · [Refits](../../../results/refits.jsonl#L40)

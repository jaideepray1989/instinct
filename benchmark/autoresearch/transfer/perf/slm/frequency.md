# Can a tiny model identify the most frequent symbol?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Small language models · perf · `transfer.slm.frequency`

## Experiment

Find the modal symbol among four tokens. Train on shuffled count profiles with one unique winner. Check whether predictions are robust to a change in ordering.

**Objective** · Minimize model elements. Mean accuracy may worsen by at most 0.02 absolute against the paired starter.

**Data** · Simulated 16-token contexts with a known prediction rule.

**Held-out workload** · Symbols cluster into runs, with occasional displaced tokens.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| mixer | `gru` | `conv`, `attention`, `ffn` |
| width | `32` | `16`, `12` |
| readout | `last` | `mean`, `gated` |

Run `python -m benchmark.autoresearch show transfer.slm.frequency` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Accuracy ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | mixer=gru · width=32 · readout=last | 7,556 | 1 | Yes |
| 2 | mixer=attention · width=16 · readout=gated | 1,717 | 1 | Yes |
| 3 | mixer=conv · width=32 · readout=gated | 7,461 | 1 | Yes |
| 4 | mixer=gru · width=32 · readout=mean | 7,556 | 1 | Yes |
| 5 | mixer=conv · width=16 · readout=last | 2,180 | 0.551432 | No |
| 6 | mixer=ffn · width=32 · readout=gated | 5,445 | 1 | Yes |
| **7** ✓ | mixer=conv · width=12 · readout=gated | 1,361 | 1 | Yes |
| 8 | mixer=ffn · width=12 · readout=last | 1,072 | 0.41276 | No |

## Held-out result

**Improved** · 768 evaluation examples. Trial 7 and the starter were retrained with the same three new seeds.

| Refit | Starter Accuracy ↑ | Selected Accuracy ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 1 | 1 | +0 |
| 2 | 1 | 1 | +0 |
| 3 | 0.996094 | 0.997396 | +0.00130208 |
| **Mean** | 0.998698 | 0.999132 | **+0.000434028** |

Model size changed from 7,556 to 1,361 elements (82.0% saved). The quality gate passed.

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 36 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Accuracy ↑ |
|---|---|---:|---:|
| Starter | mixer=gru · width=32 · readout=last | 7,556 | 0.99783 |
| Reference | mixer=ffn · width=12 · readout=mean | 1,072 | 1 |
| Control | Trial 7 | 1,361 | 0.999132 |

These scores come from a private pack drawn after the held-out result above. The control reached **96%** of the reference gain.

[Model and data code](../../../language.py) · [All trials](../../../results/search.jsonl#L44) · [Refits](../../../results/refits.jsonl#L44)

# Can a hidden state count transitions instead of token totals?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Small language models · perf · `transfer.slm.switch`

## Experiment

Classify a binary stream by whether it changes state frequently or rarely. Runs are generated from equally likely starting states. The label is the generating regime.

**Objective** · Minimize model elements. Mean accuracy may worsen by at most 0.02 absolute against the paired starter.

**Data** · Simulated 16-token contexts with a known prediction rule.

**Held-out workload** · The two transition rates become more similar.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| mixer | `gru` | `conv`, `attention`, `ffn` |
| width | `32` | `16`, `12` |
| readout | `last` | `mean`, `gated` |

Run `python -m benchmark.autoresearch show transfer.slm.switch` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Accuracy ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | mixer=gru · width=32 · readout=last | 7,490 | 0.996094 | Yes |
| **2** ✓ | mixer=gru · width=16 · readout=mean | 2,210 | 0.996094 | Yes |
| 3 | mixer=ffn · width=12 · readout=gated | 1,059 | 0.654297 | No |
| 4 | mixer=attention · width=12 · readout=gated | 1,071 | 0.794922 | No |
| 5 | mixer=attention · width=12 · readout=last | 1,058 | 0.787109 | No |
| 6 | mixer=conv · width=32 · readout=gated | 7,395 | 0.996745 | Yes |
| 7 | mixer=conv · width=16 · readout=last | 2,146 | 0.928385 | No |
| 8 | mixer=attention · width=32 · readout=last | 5,378 | 0.876953 | No |

## Held-out result

**Improved** · 768 evaluation examples. Trial 2 and the starter were retrained with the same three new seeds.

| Refit | Starter Accuracy ↑ | Selected Accuracy ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.924479 | 0.919271 | -0.00520833 |
| 2 | 0.927083 | 0.9375 | +0.0104167 |
| 3 | 0.929688 | 0.916667 | -0.0130208 |
| **Mean** | 0.927083 | 0.924479 | **-0.00260417** |

Model size changed from 7,490 to 2,210 elements (70.5% saved). The quality gate passed.

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 36 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Accuracy ↑ |
|---|---|---:|---:|
| Starter | mixer=gru · width=32 · readout=last | 7,490 | 0.93099 |
| Reference | mixer=conv · width=12 · readout=mean | 1,322 | 0.94184 |
| Control | Trial 2 | 2,210 | 0.93967 |

These scores come from a private pack drawn after the held-out result above. The control reached **86%** of the reference gain.

[Model and data code](../../../language.py) · [All trials](../../../results/search.jsonl#L52) · [Refits](../../../results/refits.jsonl#L52)

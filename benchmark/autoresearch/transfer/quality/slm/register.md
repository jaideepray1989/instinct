# Which update should a stateful reader retain?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Small language models · quality · `transfer.slm.register`

## Experiment

Each write marker stores the following token in a single register. Predict the last stored value after a variable number of irrelevant tokens. Ignore earlier writes.

**Objective** · Minimize log loss.

**Data** · Simulated 16-token contexts with a known prediction rule.

**Held-out workload** · More writes compete for the same register.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| mixer | `conv` | `gru`, `attention` |
| width | `24` | `16`, `12` |
| readout | `mean` | `gated`, `last` |

Run `python -m benchmark.autoresearch show transfer.slm.register` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | mixer=conv · width=24 · readout=mean | 4,520 | 0.119898 | Yes |
| 2 | mixer=conv · width=12 · readout=gated | 1,413 | 0.52381 | Yes |
| 3 | mixer=attention · width=24 · readout=gated | 3,441 | 1.36108 | Yes |
| 4 | mixer=conv · width=16 · readout=gated | 2,265 | 0.134184 | Yes |
| **5** ✓ | mixer=gru · width=24 · readout=gated | 4,641 | 0.013306 | Yes |
| 6 | mixer=conv · width=12 · readout=last | 1,400 | 1.27454 | Yes |
| 7 | mixer=attention · width=16 · readout=last | 1,768 | 1.71897 | Yes |
| 8 | mixer=attention · width=16 · readout=gated | 1,785 | 1.41717 | Yes |

## Held-out result

**Improved** · 768 evaluation examples. Trial 5 and the starter were retrained with the same three new seeds.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.0878129 | 0.0631537 | +0.0246593 |
| 2 | 0.187953 | 0.0772329 | +0.11072 |
| 3 | 0.230038 | 0.0472536 | +0.182784 |
| **Mean** | 0.168601 | 0.0625467 | **+0.106055** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 27 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Log loss ↓ |
|---|---|---:|---:|
| Starter | mixer=conv · width=24 · readout=mean | 4,520 | 0.138714 |
| Reference | mixer=gru · width=24 · readout=last | 4,616 | 0.00962204 |
| Control | Trial 5 | 4,641 | 0.0429117 |

These scores come from a private pack drawn after the held-out result above. The control reached **74%** of the reference gain.

[Model and data code](../../../language.py) · [All trials](../../../results/search.jsonl#L47) · [Refits](../../../results/refits.jsonl#L47)

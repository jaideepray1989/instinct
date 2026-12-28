# Which pooling strategy estimates a weak global consensus?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Small language models · quality · `transfer.slm.consensus`

## Experiment

A sequence contains votes for one of two outcomes plus irrelevant tokens. Predict the majority. Votes are shuffled and the orientation of the winning side is random.

**Objective** · Minimize log loss.

**Data** · Simulated 16-token contexts with a known prediction rule.

**Held-out workload** · The winning side has a narrower margin.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| mixer | `conv` | `gru`, `attention` |
| width | `24` | `16`, `12` |
| readout | `mean` | `gated`, `last` |
| experts | `shared` | `mixture` |

Run `python -m benchmark.autoresearch show transfer.slm.consensus` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| **1** ✓ | mixer=conv · width=24 · readout=mean · experts=shared | 4,370 | 0.000214068 | Yes |
| 2 | mixer=attention · width=16 · readout=gated · experts=mixture | 1,802 | 0.000816736 | Yes |
| 3 | mixer=attention · width=12 · readout=gated · experts=mixture | 1,162 | 0.00128912 | Yes |
| 4 | mixer=gru · width=16 · readout=last · experts=shared | 2,210 | 0.000834115 | Yes |
| 5 | mixer=gru · width=24 · readout=gated · experts=shared | 4,491 | 0.000339071 | Yes |
| 6 | mixer=gru · width=24 · readout=gated · experts=mixture | 4,666 | 0.00029795 | Yes |
| 7 | mixer=gru · width=16 · readout=gated · experts=mixture | 2,346 | 0.000742726 | Yes |
| 8 | mixer=attention · width=12 · readout=gated · experts=shared | 1,071 | 0.0016064 | Yes |

## Held-out result

**Starter retained** · 768 evaluation examples. The unchanged starter is the selected model, so each fit is reused.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.0396611 | 0.0396611 | +0 |
| 2 | 0.0334255 | 0.0334255 | +0 |
| 3 | 0.282929 | 0.282929 | +0 |
| **Mean** | 0.118672 | 0.118672 | **+0** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 54 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Log loss ↓ |
|---|---|---:|---:|
| Starter | mixer=conv · width=24 · readout=mean · experts=shared | 4,370 | 0.797315 |
| Reference | mixer=conv · width=24 · readout=mean · experts=mixture | 4,545 | 0.0164754 |
| Control | Trial 1 | 4,370 | 0.797315 |

These scores come from a private pack drawn after the held-out result above. The control reached **0%** of the reference gain.

[Model and data code](../../../language.py) · [All trials](../../../results/search.jsonl#L41) · [Refits](../../../results/refits.jsonl#L41)

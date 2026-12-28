# What kind of statement follows a line boundary?

[Instinct](../../../README.md) › [Plateau](../../README.md) › Small language models · quality · `plateau.slm.statement`

## Experiment

After a completed Python statement, predict how the next one begins. Classes are definition or import, control flow, exit or yield, identifier and other. The prefix retains earlier logical line boundaries and erases identifier spelling. Use exactly the supplied 16-symbol prefix and one learned decoder.

**Objective** · Minimize log loss.

**Data** · Python token streams from 12 scikit-learn 1.8.0 modules listed in plateau_sequence.py.

**Held-out workload** · Transfer to feature selection, density clustering, splitters and pairwise metrics. Files are disjoint. Normalized prefixes can recur.

Each fit uses 80 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| mixer | `conv3` | `dilated`, `attention`, `gru` |
| readout | `last` | `mean`, `query` |
| width | `24` | `16`, `10` |
| position | `none` | `learned` |
| head | `linear` | `residual` |

[Example architecture](../../../configs/examples/plateau.slm.statement.json) · [How to submit a JSON configuration](../../../configs/README.md#propose-a-model)

## Resume a stalled search

This grid has 144 configurations. The last two trials in the optional four-trial history did not improve the incumbent. Of the 32 configurations [screened on validation](../../../PROTOCOL.md#plateau-starts), 4 untried choices beat the incumbent. These historical counts predate the [current scoring rules](../../../SCORING.md). Test whether your improvement survives retraining on new seeds.

`python -m benchmark.autoresearch start plateau.slm.statement .grove/statement.json --plateau`

Trial 2 is the incumbent. Four trials remain. Use `lock --pick N` to choose the final experiment explicitly.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | mixer=conv3 · readout=last · width=24 · position=none · head=linear | 2,261 | 1.29867 | Yes |
| 2 | mixer=dilated · readout=mean · width=24 · position=learned · head=linear | 4,397 | 1.16126 | Yes |
| 3 | mixer=attention · readout=mean · width=24 · position=learned · head=residual | 3,893 | 1.16719 | Yes |
| 4 | mixer=gru · readout=mean · width=10 · position=learned · head=linear | 1,035 | 1.31044 | Yes |

Run `python -m benchmark.autoresearch show plateau.slm.statement` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Equal savings favor better quality. Equal quality on quality tasks favors the smaller model.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | mixer=conv3 · readout=last · width=24 · position=none · head=linear | 2,261 | 1.29867 | Yes |
| **2** ✓ | mixer=attention · readout=mean · width=24 · position=learned · head=residual | 3,893 | 1.16719 | Yes |
| 3 | mixer=gru · readout=mean · width=10 · position=learned · head=linear | 1,035 | 1.31044 | Yes |
| 4 | mixer=attention · readout=mean · width=10 · position=none · head=linear | 545 | 1.29171 | Yes |
| 5 | mixer=attention · readout=last · width=16 · position=learned · head=residual | 1,957 | 1.24775 | Yes |
| 6 | mixer=dilated · readout=last · width=10 · position=none · head=residual | 1,055 | 1.26168 | Yes |
| 7 | mixer=attention · readout=last · width=10 · position=none · head=residual | 765 | 1.34333 | Yes |
| 8 | mixer=dilated · readout=last · width=24 · position=none · head=linear | 4,013 | 1.21741 | Yes |

## Held-out result

**Improved** · 1,024 evaluation examples. Trial 2 and the starter were retrained with the same three new seeds.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 1.3487 | 1.28092 | +0.0677837 |
| 2 | 1.36127 | 1.25002 | +0.111251 |
| 3 | 1.3749 | 1.27373 | +0.101177 |
| **Mean** | 1.36162 | 1.26822 | **+0.0934038** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 144 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Log loss ↓ |
|---|---|---:|---:|
| Starter | mixer=conv3 · readout=last · width=24 · position=none · head=linear | 2,261 | 1.3478 |
| Reference | mixer=gru · readout=last · width=16 · position=learned · head=residual | 2,773 | 1.26551 |
| Control | Trial 2 | 3,893 | 1.27995 |

These scores come from a private pack drawn after the held-out result above. The control reached **82%** of the reference gain.

[Model and data code](../../../plateau_sequence.py) · [All trials](../../../results/search.jsonl#L88) · [Refits](../../../results/refits.jsonl#L88)

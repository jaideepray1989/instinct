# Which operator family follows a code prefix?

[Instinct](../../../README.md) › [Plateau](../../README.md) › Small language models · quality · `plateau.slm.operator`

## Experiment

A completion system is told an operator comes next. Predict one of six families from normalized Python tokens. Identifiers and literals have lost their spelling. Classes are opening, closing, punctuation, assignment, comparison and other. Use exactly the supplied 16-symbol prefix and one learned decoder.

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

[Example architecture](../../../configs/examples/plateau.slm.operator.json) · [How to submit a JSON configuration](../../../configs/README.md#propose-a-model)

## Resume a stalled search

This grid has 144 configurations. The last two trials in the optional four-trial history did not improve the incumbent. Of the 32 configurations [screened on validation](../../../PROTOCOL.md#plateau-starts), 4 untried choices beat the incumbent. These historical counts predate the [current scoring rules](../../../SCORING.md). Test whether your improvement survives retraining on new seeds.

`python -m benchmark.autoresearch start plateau.slm.operator .grove/operator.json --plateau`

Trial 2 is the incumbent. Four trials remain. Use `lock --pick N` to choose the final experiment explicitly.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | mixer=conv3 · readout=last · width=24 · position=none · head=linear | 2,286 | 1.1696 | Yes |
| 2 | mixer=dilated · readout=last · width=16 · position=none · head=residual | 2,470 | 1.12495 | Yes |
| 3 | mixer=gru · readout=last · width=16 · position=none · head=linear | 1,990 | 1.18247 | Yes |
| 4 | mixer=attention · readout=mean · width=10 · position=learned · head=residual | 936 | 1.40928 | Yes |

Run `python -m benchmark.autoresearch show plateau.slm.operator` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Equal savings favor better quality. Equal quality on quality tasks favors the smaller model.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | mixer=conv3 · readout=last · width=24 · position=none · head=linear | 2,286 | 1.1696 | Yes |
| **2** ✓ | mixer=gru · readout=last · width=24 · position=none · head=residual | 5,334 | 1.09034 | Yes |
| 3 | mixer=gru · readout=last · width=16 · position=none · head=linear | 1,990 | 1.18247 | Yes |
| 4 | mixer=attention · readout=mean · width=10 · position=learned · head=residual | 936 | 1.40928 | Yes |
| 5 | mixer=conv3 · readout=mean · width=16 · position=none · head=linear | 1,142 | 1.38807 | Yes |
| 6 | mixer=gru · readout=last · width=24 · position=none · head=linear | 4,134 | 1.11941 | Yes |
| 7 | mixer=conv3 · readout=query · width=10 · position=learned · head=residual | 1,026 | 1.26253 | Yes |
| 8 | mixer=attention · readout=query · width=10 · position=learned · head=residual | 1,046 | 1.29062 | Yes |

## Held-out result

**Improved** · 1,024 evaluation examples. Trial 2 and the starter were retrained with the same three new seeds.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 1.18739 | 1.11149 | +0.0759062 |
| 2 | 1.16244 | 1.13255 | +0.0298963 |
| 3 | 1.17589 | 1.08579 | +0.0901009 |
| **Mean** | 1.17524 | 1.10994 | **+0.0653011** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 144 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Log loss ↓ |
|---|---|---:|---:|
| Starter | mixer=conv3 · readout=last · width=24 · position=none · head=linear | 2,286 | 1.1887 |
| Reference | mixer=gru · readout=last · width=24 · position=learned · head=residual | 5,718 | 1.14171 |
| Control | Trial 2 | 5,334 | 1.14254 |

These scores come from a private pack drawn after the held-out result above. The control reached **98%** of the reference gain and matched the reference.

[Model and data code](../../../plateau_sequence.py) · [All trials](../../../results/search.jsonl#L87) · [Refits](../../../results/refits.jsonl#L87)

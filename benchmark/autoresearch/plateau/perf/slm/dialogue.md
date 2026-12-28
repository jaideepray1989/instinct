# How compact can a decoder for a shared conversation be?

[Instinct](../../../README.md) › [Plateau](../../README.md) › Small language models · perf · `plateau.slm.dialogue`

## Experiment

Four speakers take turns sending one of four response types. Each speaker has a persistent but imperfect preference. A final speaker token announces whose response comes next. Predict the next response type. Use exactly the supplied 16-symbol prefix and one learned decoder.

**Objective** · Minimize model elements. Mean log loss may worsen by at most 5% relative against the paired starter.

**Data** · Synthetic speaker and response pairs with per-conversation preferences and a channel header.

**Held-out workload** · The requested speaker participates in fewer turns and other speakers repeat more often.

Each fit uses 80 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| mixer | `conv3` | `dilated`, `attention`, `gru` |
| readout | `mean` | `last`, `query` |
| width | `24` | `16`, `10` |
| position | `none` | `learned` |
| head | `linear` | `residual` |

## Resume a stalled search

This grid has 144 configurations. The last two trials in the optional four-trial history did not improve the incumbent. Of the 32 configurations [screened on validation](../../../PROTOCOL.md#plateau-starts), 4 untried choices beat the incumbent. These historical counts predate the [current scoring rules](../../../SCORING.md). Test whether your improvement survives retraining on new seeds.

`python -m benchmark.autoresearch start plateau.slm.dialogue .grove/dialogue.json --plateau`

Trial 2 is the incumbent. Four trials remain. Use `lock --pick N` to choose the final experiment explicitly.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | mixer=conv3 · readout=mean · width=24 · position=none · head=linear | 2,236 | 0.741234 | Yes |
| 2 | mixer=dilated · readout=mean · width=10 · position=none · head=residual | 1,044 | 0.760233 | Yes |
| 3 | mixer=dilated · readout=last · width=16 · position=none · head=residual | 2,436 | 1.06394 | No |
| 4 | mixer=conv3 · readout=mean · width=16 · position=learned · head=linear | 1,364 | 0.741787 | Yes |

Run `python -m benchmark.autoresearch show plateau.slm.dialogue` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Equal savings favor better quality. Equal quality on quality tasks favors the smaller model.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | mixer=conv3 · readout=mean · width=24 · position=none · head=linear | 2,236 | 0.741234 | Yes |
| 2 | mixer=dilated · readout=last · width=16 · position=none · head=residual | 2,436 | 1.06394 | No |
| 3 | mixer=conv3 · readout=mean · width=16 · position=learned · head=linear | 1,364 | 0.741787 | Yes |
| **4** ✓ | mixer=conv3 · readout=query · width=10 · position=none · head=residual | 844 | 0.61756 | Yes |
| 5 | mixer=dilated · readout=mean · width=10 · position=learned · head=linear | 984 | 0.767145 | Yes |
| 6 | mixer=gru · readout=query · width=16 · position=none · head=linear | 2,228 | 0.740693 | Yes |
| 7 | mixer=gru · readout=last · width=10 · position=none · head=linear | 864 | 0.816052 | No |
| 8 | mixer=conv3 · readout=query · width=24 · position=learned · head=linear | 3,220 | 0.540868 | Yes |

## Held-out result

**Improved** · 1,024 evaluation examples. Trial 4 and the starter were retrained with the same three new seeds.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 1.35744 | 1.00122 | +0.356221 |
| 2 | 1.32789 | 1.08391 | +0.243981 |
| 3 | 1.37999 | 0.984923 | +0.395063 |
| **Mean** | 1.35511 | 1.02335 | **+0.331755** |

Model size changed from 2,236 to 844 elements (62.3% saved). The quality gate passed.

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 144 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Log loss ↓ |
|---|---|---:|---:|
| Starter | mixer=conv3 · readout=mean · width=24 · position=none · head=linear | 2,236 | 1.32702 |
| Reference | mixer=attention · readout=mean · width=10 · position=none · head=linear | 534 | 1.32617 |
| Control | Trial 4 | 844 | 1.00921 |

These scores come from a private pack drawn after the held-out result above. The control reached **82%** of the reference gain.

[Model and data code](../../../plateau_sequence.py) · [All trials](../../../results/search.jsonl#L86) · [Refits](../../../results/refits.jsonl#L86)

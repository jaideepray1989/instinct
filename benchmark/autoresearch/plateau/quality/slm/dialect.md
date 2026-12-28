# How long should a decoder trust a local dialect?

[Instinct](../../../README.md) › [Plateau](../../README.md) › Small language models · quality · `plateau.slm.dialect`

## Experiment

A bilingual stream switches between two styles. Within a style, each word has a preferred successor. Estimate the next-word distribution over eight words. Both styles use exactly the same vocabulary. Use exactly the supplied 16-symbol prefix and one learned decoder.

**Objective** · Minimize log loss.

**Data** · Synthetic switching Markov chain with opposing transition directions and occasional jumps.

**Held-out workload** · Shorter stretches of one dialect increase the chance that old transitions mislead.

Each fit uses 80 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| mixer | `attention` | `conv3`, `dilated`, `gru` |
| readout | `last` | `mean`, `query` |
| width | `24` | `16`, `10` |
| position | `none` | `learned` |
| head | `linear` | `residual` |

## Resume a stalled search

This grid has 144 configurations. The last two trials in the optional four-trial history did not improve the incumbent. Of the 32 configurations [screened on validation](../../../PROTOCOL.md#plateau-starts), 4 untried choices beat the incumbent. These historical counts predate the [current scoring rules](../../../SCORING.md). Test whether your improvement survives retraining on new seeds.

`python -m benchmark.autoresearch start plateau.slm.dialect .grove/dialect.json --plateau`

Trial 2 is the incumbent. Four trials remain. Use `lock --pick N` to choose the final experiment explicitly.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | mixer=attention · readout=last · width=24 · position=none · head=linear | 2,384 | 1.09449 | Yes |
| 2 | mixer=gru · readout=last · width=16 · position=learned · head=residual | 2,824 | 0.8624 | Yes |
| 3 | mixer=gru · readout=mean · width=10 · position=learned · head=linear | 1,068 | 2.05139 | Yes |
| 4 | mixer=dilated · readout=query · width=10 · position=none · head=residual | 1,198 | 1.12328 | Yes |

Run `python -m benchmark.autoresearch show plateau.slm.dialect` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Equal savings favor better quality. Equal quality on quality tasks favors the smaller model.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | mixer=attention · readout=last · width=24 · position=none · head=linear | 2,384 | 1.09449 | Yes |
| 2 | mixer=gru · readout=mean · width=10 · position=learned · head=linear | 1,068 | 2.05139 | Yes |
| 3 | mixer=dilated · readout=query · width=10 · position=none · head=residual | 1,198 | 1.12328 | Yes |
| **4** ✓ | mixer=dilated · readout=query · width=24 · position=learned · head=residual | 6,272 | 0.91042 | Yes |
| 5 | mixer=attention · readout=mean · width=16 · position=none · head=residual | 1,752 | 2.02928 | Yes |
| 6 | mixer=gru · readout=query · width=16 · position=learned · head=linear | 2,552 | 1.48127 | Yes |
| 7 | mixer=dilated · readout=mean · width=24 · position=none · head=residual | 5,288 | 1.64061 | Yes |
| 8 | mixer=gru · readout=mean · width=24 · position=none · head=residual | 5,384 | 2.06474 | Yes |

## Held-out result

**Regressed** · 1,024 evaluation examples. Trial 4 and the starter were retrained with the same three new seeds.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 1.17043 | 1.22092 | -0.05049 |
| 2 | 1.15084 | 1.17705 | -0.0262024 |
| 3 | 1.18437 | 1.26482 | -0.0804515 |
| **Mean** | 1.16855 | 1.22093 | **-0.0523813** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 144 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Log loss ↓ |
|---|---|---:|---:|
| Starter | mixer=attention · readout=last · width=24 · position=none · head=linear | 2,384 | 1.07631 |
| Reference | mixer=gru · readout=last · width=24 · position=learned · head=linear | 4,568 | 1.01641 |
| Control | Trial 4 | 6,272 | 1.18739 |

These scores come from a private pack drawn after the held-out result above. The control reached **0%** of the reference gain.

[Model and data code](../../../plateau_sequence.py) · [All trials](../../../results/search.jsonl#L85) · [Refits](../../../results/refits.jsonl#L85)

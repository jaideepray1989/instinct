# Can the decoder resist intervening noun phrases?

[Instinct](../../../README.md) › [Plateau](../../README.md) › Small language models · quality · `plateau.slm.agreement`

## Experiment

Predict a four-way verb ending. The governing noun and intervening nouns each carry inflectional information. A phrase introducer indicates grammatical role. Surface forms sometimes disagree with the intended ending. Use exactly the supplied 16-symbol prefix and one learned decoder.

**Objective** · Minimize log loss.

**Data** · Synthetic agreement grammar with a subject, modifiers, distractors and lexical noise.

**Held-out workload** · More competing noun phrases intervene before the verb.

Each fit uses 80 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| mixer | `conv3` | `dilated`, `attention`, `gru` |
| readout | `last` | `mean`, `query` |
| width | `24` | `16`, `10` |
| position | `none` | `learned` |
| head | `linear` | `residual` |

## Resume a stalled search

This grid has 144 configurations. The last two trials in the optional four-trial history did not improve the incumbent. Of the 32 configurations [screened on validation](../../../PROTOCOL.md#plateau-starts), 4 untried choices beat the incumbent. These historical counts predate the [current scoring rules](../../../SCORING.md). Test whether your improvement survives retraining on new seeds.

`python -m benchmark.autoresearch start plateau.slm.agreement .grove/agreement.json --plateau`

Trial 2 is the incumbent. Four trials remain. Use `lock --pick N` to choose the final experiment explicitly.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | mixer=conv3 · readout=last · width=24 · position=none · head=linear | 2,236 | 1.40054 | Yes |
| 2 | mixer=dilated · readout=query · width=10 · position=none · head=residual | 1,154 | 0.296512 | Yes |
| 3 | mixer=dilated · readout=query · width=24 · position=learned · head=residual | 6,172 | 0.302143 | Yes |
| 4 | mixer=gru · readout=last · width=10 · position=learned · head=residual | 1,244 | 1.128 | Yes |

Run `python -m benchmark.autoresearch show plateau.slm.agreement` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Equal savings favor better quality. Equal quality on quality tasks favors the smaller model.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | mixer=conv3 · readout=last · width=24 · position=none · head=linear | 2,236 | 1.40054 | Yes |
| 2 | mixer=dilated · readout=query · width=24 · position=learned · head=residual | 6,172 | 0.302143 | Yes |
| 3 | mixer=gru · readout=last · width=10 · position=learned · head=residual | 1,244 | 1.128 | Yes |
| 4 | mixer=conv3 · readout=mean · width=16 · position=none · head=residual | 1,652 | 0.382082 | Yes |
| **5** ✓ | mixer=conv3 · readout=query · width=16 · position=learned · head=linear | 1,636 | 0.291904 | Yes |
| 6 | mixer=conv3 · readout=last · width=10 · position=learned · head=linear | 674 | 1.3917 | Yes |
| 7 | mixer=conv3 · readout=last · width=16 · position=none · head=residual | 1,652 | 1.39614 | Yes |
| 8 | mixer=dilated · readout=mean · width=10 · position=none · head=linear | 824 | 0.472236 | Yes |

## Held-out result

**Improved** · 1,024 evaluation examples. Trial 5 and the starter were retrained with the same three new seeds.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 1.39741 | 0.290367 | +1.10705 |
| 2 | 1.39779 | 0.293704 | +1.10409 |
| 3 | 1.40092 | 0.304731 | +1.09619 |
| **Mean** | 1.39871 | 0.296268 | **+1.10244** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 144 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Log loss ↓ |
|---|---|---:|---:|
| Starter | mixer=conv3 · readout=last · width=24 · position=none · head=linear | 2,236 | 1.40243 |
| Reference | mixer=gru · readout=query · width=24 · position=learned · head=linear | 5,068 | 0.325513 |
| Control | Trial 5 | 1,636 | 0.333528 |

These scores come from a private pack drawn after the held-out result above. The control reached **99%** of the reference gain.

[Model and data code](../../../plateau_sequence.py) · [All trials](../../../results/search.jsonl#L84) · [Refits](../../../results/refits.jsonl#L84)

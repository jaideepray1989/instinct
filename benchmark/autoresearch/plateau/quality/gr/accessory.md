# Can a decoder distinguish purchases from gift browsing?

[Instinct](../../../README.md) › [Plateau](../../README.md) › Generative retrieval · quality · `plateau.gr.accessory`

## Experiment

An order for a device often leads to a compatible accessory. A context score indicates how likely each event was a purchase. Recent browsing may be unrelated. A slot describes a compatibility standard shared across groups. Each of twelve events carries group, slot, context signal and age, oldest first. Predict a group and then a conditional slot. Rank all 64 items.

**Objective** · Maximize NDCG@10.

**Data** · Simulated event histories. A device purchase predicts a complementary category, with exploratory clicks before and after.

**Held-out workload** · Gift browsing lasts longer after the device purchase.

Each fit uses 96 AdamW steps at 0.008, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| events | `add` | `gated`, `pair`, `cross` |
| summary | `average` | `recent`, `attention`, `signed` |
| slots | `local` | `shared`, `factorized` |
| width | `24` | `16`, `10` |

## Resume a stalled search

This grid has 144 configurations. The last two trials in the optional four-trial history did not improve the incumbent. Of the 32 configurations [screened on validation](../../../PROTOCOL.md#plateau-starts), 4 untried choices beat the incumbent. These historical counts predate the [current scoring rules](../../../SCORING.md). Test whether your improvement survives retraining on new seeds.

`python -m benchmark.autoresearch start plateau.gr.accessory .grove/accessory.json --plateau`

Trial 2 is the incumbent. Four trials remain. Use `lock --pick N` to choose the final experiment explicitly.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | events=add · summary=average · slots=local · width=24 | 2,256 | 0.608744 | Yes |
| 2 | events=add · summary=attention · slots=shared · width=24 | 1,257 | 0.939618 | Yes |
| 3 | events=cross · summary=attention · slots=local · width=24 | 2,641 | 0.936692 | Yes |
| 4 | events=gated · summary=recent · slots=local · width=24 | 2,256 | 0.528213 | Yes |

Run `python -m benchmark.autoresearch show plateau.gr.accessory` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Equal savings favor better quality. Equal quality on quality tasks favors the smaller model.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | events=add · summary=average · slots=local · width=24 | 2,256 | 0.608744 | Yes |
| **2** ✓ | events=cross · summary=attention · slots=local · width=24 | 2,641 | 0.936692 | Yes |
| 3 | events=gated · summary=recent · slots=local · width=24 | 2,256 | 0.528213 | Yes |
| 4 | events=pair · summary=average · slots=local · width=24 | 3,792 | 0.613954 | Yes |
| 5 | events=add · summary=recent · slots=shared · width=16 | 640 | 0.478272 | Yes |
| 6 | events=add · summary=recent · slots=local · width=24 | 2,256 | 0.483845 | Yes |
| 7 | events=pair · summary=recent · slots=shared · width=16 | 1,664 | 0.445318 | Yes |
| 8 | events=gated · summary=recent · slots=factorized · width=10 | 750 | 0.483916 | Yes |

## Held-out result

**Improved** · 1,024 evaluation examples. Trial 2 and the starter were retrained with the same three new seeds.

| Refit | Starter NDCG@10 ↑ | Selected NDCG@10 ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.599119 | 0.876678 | +0.277559 |
| 2 | 0.59957 | 0.90028 | +0.300711 |
| 3 | 0.590921 | 0.884521 | +0.293599 |
| **Mean** | 0.596536 | 0.88716 | **+0.290623** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 144 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test NDCG@10 ↑ |
|---|---|---:|---:|
| Starter | events=add · summary=average · slots=local · width=24 | 2,256 | 0.615167 |
| Reference | events=add · summary=attention · slots=local · width=16 | 1,769 | 0.941937 |
| Control | Trial 2 | 2,641 | 0.913657 |

These scores come from a private pack drawn after the held-out result above. The control reached **91%** of the reference gain.

[Model and data code](../../../plateau_sequence.py) · [All trials](../../../results/search.jsonl#L76) · [Refits](../../../results/refits.jsonl#L76)

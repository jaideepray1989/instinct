# Which content stream will resume after a channel switch?

[Instinct](../../../README.md) › [Plateau](../../README.md) › Generative retrieval · quality · `plateau.gr.alternation`

## Experiment

A reader follows two serials on alternating channels. The signal records channel membership relative to the requested channel. The reader advances within a series but sometimes rereads. Use channel and order to predict the next installment. Each of twelve events carries group, slot, context signal and age, oldest first. Predict a group and then a conditional slot. Rank all 64 items.

**Objective** · Maximize NDCG@10.

**Data** · Simulated event histories. Two interleaved cyclic eight-part serials with skipped visits and rereads.

**Held-out workload** · The other serial runs for longer before the reader switches back.

Each fit uses 96 AdamW steps at 0.008, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| events | `add` | `gated`, `pair`, `cross` |
| summary | `average` | `recent`, `attention`, `signed` |
| slots | `local` | `shared`, `factorized` |
| width | `24` | `16`, `10` |

## Resume a stalled search

This grid has 144 configurations. The last two trials in the optional four-trial history did not improve the incumbent. Of the 32 configurations [screened on validation](../../../PROTOCOL.md#plateau-starts), 4 untried choices beat the incumbent. These historical counts predate the [current scoring rules](../../../SCORING.md). Test whether your improvement survives retraining on new seeds.

`python -m benchmark.autoresearch start plateau.gr.alternation .grove/alternation.json --plateau`

Trial 2 is the incumbent. Four trials remain. Use `lock --pick N` to choose the final experiment explicitly.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | events=add · summary=average · slots=local · width=24 | 2,256 | 0.379342 | Yes |
| 2 | events=cross · summary=attention · slots=shared · width=16 | 913 | 0.772276 | Yes |
| 3 | events=gated · summary=average · slots=shared · width=16 | 640 | 0.605528 | Yes |
| 4 | events=add · summary=average · slots=shared · width=10 | 430 | 0.360112 | Yes |

Run `python -m benchmark.autoresearch show plateau.gr.alternation` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Equal savings favor better quality. Equal quality on quality tasks favors the smaller model.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | events=add · summary=average · slots=local · width=24 | 2,256 | 0.379342 | Yes |
| 2 | events=gated · summary=average · slots=shared · width=16 | 640 | 0.605528 | Yes |
| 3 | events=add · summary=average · slots=shared · width=10 | 430 | 0.360112 | Yes |
| 4 | events=pair · summary=attention · slots=shared · width=16 | 1,905 | 0.833332 | Yes |
| 5 | events=gated · summary=average · slots=factorized · width=24 | 1,688 | 0.639609 | Yes |
| **6** ✓ | events=gated · summary=attention · slots=factorized · width=24 | 2,025 | 0.854759 | Yes |
| 7 | events=cross · summary=recent · slots=local · width=24 | 2,304 | 0.626879 | Yes |
| 8 | events=pair · summary=recent · slots=local · width=10 | 1,622 | 0.335125 | Yes |

## Held-out result

**Improved** · 1,024 evaluation examples. Trial 6 and the starter were retrained with the same three new seeds.

| Refit | Starter NDCG@10 ↑ | Selected NDCG@10 ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.253361 | 0.851396 | +0.598035 |
| 2 | 0.229833 | 0.843281 | +0.613449 |
| 3 | 0.229691 | 0.892378 | +0.662687 |
| **Mean** | 0.237628 | 0.862352 | **+0.624723** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 144 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test NDCG@10 ↑ |
|---|---|---:|---:|
| Starter | events=add · summary=average · slots=local · width=24 | 2,256 | 0.231398 |
| Reference | events=pair · summary=attention · slots=factorized · width=24 | 3,561 | 0.859278 |
| Control | Trial 6 | 2,025 | 0.830388 |

These scores come from a private pack drawn after the held-out result above. The control reached **95%** of the reference gain.

[Model and data code](../../../plateau_sequence.py) · [All trials](../../../results/search.jsonl#L77) · [Refits](../../../results/refits.jsonl#L77)

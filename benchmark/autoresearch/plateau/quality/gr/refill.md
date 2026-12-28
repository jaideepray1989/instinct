# Which item is approaching its replacement interval?

[Instinct](../../../README.md) › [Plateau](../../README.md) › Generative retrieval · quality · `plateau.gr.refill`

## Experiment

The context signal is an estimated service interval. Age and interval use the same time unit. Predict the item due for replacement among competing service requests. Each of twelve events carries group, slot, context signal and age, oldest first. Predict a group and then a conditional slot. Rank all 64 items.

**Objective** · Maximize NDCG@10.

**Data** · Simulated event histories. Twelve distinct service records with noisy lifetimes and stochastic replacement near expiry.

**Held-out workload** · Equipment is older and has longer service intervals.

Each fit uses 96 AdamW steps at 0.008, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| events | `add` | `gated`, `pair`, `cross` |
| summary | `average` | `recent`, `attention`, `signed` |
| slots | `local` | `shared`, `factorized` |
| width | `24` | `16`, `10` |

## Resume a stalled search

This grid has 144 configurations. The last two trials in the optional four-trial history did not improve the incumbent. Of the 32 configurations [screened on validation](../../../PROTOCOL.md#plateau-starts), 4 untried choices beat the incumbent. These historical counts predate the [current scoring rules](../../../SCORING.md). Test whether your improvement survives retraining on new seeds.

`python -m benchmark.autoresearch start plateau.gr.refill .grove/refill.json --plateau`

Trial 2 is the incumbent. Four trials remain. Use `lock --pick N` to choose the final experiment explicitly.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | events=add · summary=average · slots=local · width=24 | 2,256 | 0.157813 | Yes |
| 2 | events=add · summary=attention · slots=shared · width=24 | 1,257 | 0.180808 | Yes |
| 3 | events=cross · summary=average · slots=factorized · width=16 | 1,184 | 0.173422 | Yes |
| 4 | events=gated · summary=attention · slots=local · width=16 | 1,769 | 0.164943 | Yes |

Run `python -m benchmark.autoresearch show plateau.gr.refill` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Equal savings favor better quality. Equal quality on quality tasks favors the smaller model.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | events=add · summary=average · slots=local · width=24 | 2,256 | 0.157813 | Yes |
| 2 | events=cross · summary=average · slots=factorized · width=16 | 1,184 | 0.173422 | Yes |
| 3 | events=gated · summary=attention · slots=local · width=16 | 1,769 | 0.164943 | Yes |
| 4 | events=gated · summary=signed · slots=local · width=16 | 1,769 | 0.134685 | Yes |
| 5 | events=pair · summary=attention · slots=factorized · width=10 | 1,559 | 0.139736 | Yes |
| 6 | events=add · summary=average · slots=shared · width=16 | 640 | 0.151681 | Yes |
| **7** ✓ | events=cross · summary=attention · slots=factorized · width=24 | 2,073 | 0.194772 | Yes |
| 8 | events=pair · summary=recent · slots=factorized · width=16 | 2,176 | 0.0788271 | Yes |

## Held-out result

**Improved** · 1,024 evaluation examples. Trial 7 and the starter were retrained with the same three new seeds.

| Refit | Starter NDCG@10 ↑ | Selected NDCG@10 ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.150879 | 0.212458 | +0.0615786 |
| 2 | 0.147195 | 0.211614 | +0.0644188 |
| 3 | 0.158722 | 0.204131 | +0.0454096 |
| **Mean** | 0.152265 | 0.209401 | **+0.0571356** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 144 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test NDCG@10 ↑ |
|---|---|---:|---:|
| Starter | events=add · summary=average · slots=local · width=24 | 2,256 | 0.153346 |
| Reference | events=cross · summary=attention · slots=shared · width=24 | 1,305 | 0.21216 |
| Control | Trial 7 | 2,073 | 0.211203 |

These scores come from a private pack drawn after the held-out result above. The control reached **98%** of the reference gain and matched the reference.

[Model and data code](../../../plateau_sequence.py) · [All trials](../../../results/search.jsonl#L80) · [Refits](../../../results/refits.jsonl#L80)

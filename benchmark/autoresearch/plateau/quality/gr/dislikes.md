# Can the next-item model exploit explicit negative feedback?

[Instinct](../../../README.md) › [Plateau](../../README.md) › Generative retrieval · quality · `plateau.gr.dislikes`

## Experiment

Signed feedback accompanies each item. The most frequently displayed products can attract negative reactions. Predict the next product a customer will choose. Each of twelve events carries group, slot, context signal and age, oldest first. Predict a group and then a conditional slot. Rank all 64 items.

**Objective** · Maximize NDCG@10.

**Data** · Simulated event histories. Mixtures of liked, rejected and exploratory exposures with noisy feedback and independent substitutions.

**Held-out workload** · Rejected items occupy a larger fraction of recent impressions.

Each fit uses 96 AdamW steps at 0.008, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| events | `add` | `gated`, `pair`, `cross` |
| summary | `average` | `recent`, `attention`, `signed` |
| slots | `local` | `shared`, `factorized` |
| width | `24` | `16`, `10` |

## Resume a stalled search

This grid has 144 configurations. The last two trials in the optional four-trial history did not improve the incumbent. Of the 32 configurations [screened on validation](../../../PROTOCOL.md#plateau-starts), 4 untried choices beat the incumbent. These historical counts predate the [current scoring rules](../../../SCORING.md). Test whether your improvement survives retraining on new seeds.

`python -m benchmark.autoresearch start plateau.gr.dislikes .grove/dislikes.json --plateau`

Trial 2 is the incumbent. Four trials remain. Use `lock --pick N` to choose the final experiment explicitly.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | events=add · summary=average · slots=local · width=24 | 2,256 | 0.573064 | Yes |
| 2 | events=add · summary=attention · slots=shared · width=16 | 881 | 0.893585 | Yes |
| 3 | events=cross · summary=average · slots=factorized · width=16 | 1,184 | 0.842805 | Yes |
| 4 | events=gated · summary=signed · slots=factorized · width=10 | 919 | 0.669907 | Yes |

Run `python -m benchmark.autoresearch show plateau.gr.dislikes` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Equal savings favor better quality. Equal quality on quality tasks favors the smaller model.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | events=add · summary=average · slots=local · width=24 | 2,256 | 0.573064 | Yes |
| 2 | events=cross · summary=average · slots=factorized · width=16 | 1,184 | 0.842805 | Yes |
| 3 | events=cross · summary=attention · slots=factorized · width=24 | 2,073 | 0.895695 | Yes |
| 4 | events=gated · summary=signed · slots=factorized · width=10 | 919 | 0.669907 | Yes |
| 5 | events=add · summary=signed · slots=shared · width=10 | 599 | 0.678953 | Yes |
| 6 | events=add · summary=recent · slots=local · width=24 | 2,256 | 0.425389 | Yes |
| **7** ✓ | events=cross · summary=attention · slots=shared · width=24 | 1,305 | 0.896345 | Yes |
| 8 | events=cross · summary=average · slots=local · width=24 | 2,304 | 0.836669 | Yes |

## Held-out result

**Improved** · 1,024 evaluation examples. Trial 7 and the starter were retrained with the same three new seeds.

| Refit | Starter NDCG@10 ↑ | Selected NDCG@10 ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.247235 | 0.848361 | +0.601126 |
| 2 | 0.252594 | 0.842533 | +0.589939 |
| 3 | 0.252906 | 0.838251 | +0.585345 |
| **Mean** | 0.250912 | 0.843048 | **+0.592137** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 144 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test NDCG@10 ↑ |
|---|---|---:|---:|
| Starter | events=add · summary=average · slots=local · width=24 | 2,256 | 0.233507 |
| Reference | events=pair · summary=attention · slots=local · width=24 | 4,129 | 0.860006 |
| Control | Trial 7 | 1,305 | 0.853709 |

These scores come from a private pack drawn after the held-out result above. The control reached **99%** of the reference gain.

[Model and data code](../../../plateau_sequence.py) · [All trials](../../../results/search.jsonl#L78) · [Refits](../../../results/refits.jsonl#L78)

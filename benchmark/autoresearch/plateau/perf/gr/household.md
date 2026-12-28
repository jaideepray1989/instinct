# How small can a shared television recommender be?

[Instinct](../../../README.md) › [Plateau](../../README.md) › Generative retrieval · perf · `plateau.gr.household`

## Experiment

A household shares a screen. The signal is an estimate of whether the current viewer was present at each historical event. Genres and subgenres both matter. Choose a compact conditional decoder without losing ranking quality. Each of twelve events carries group, slot, context signal and age, oldest first. Predict a group and then a conditional slot. Rank all 64 items.

**Objective** · Minimize model elements. Mean NDCG@10 may worsen by at most 0.02 absolute against the paired starter.

**Data** · Simulated event histories. Three viewers with independently sampled preferences and imperfect presence estimates.

**Held-out workload** · The presence signal becomes noisier and viewing histories are less balanced.

Each fit uses 96 AdamW steps at 0.008, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| events | `add` | `gated`, `pair`, `cross` |
| summary | `average` | `recent`, `attention`, `signed` |
| slots | `local` | `shared`, `factorized` |
| width | `24` | `16`, `10` |

## Resume a stalled search

This grid has 144 configurations. The last two trials in the optional four-trial history did not improve the incumbent. Of the 32 configurations [screened on validation](../../../PROTOCOL.md#plateau-starts), 4 untried choices beat the incumbent. These historical counts predate the [current scoring rules](../../../SCORING.md). Test whether your improvement survives retraining on new seeds.

`python -m benchmark.autoresearch start plateau.gr.household .grove/household.json --plateau`

Trial 2 is the incumbent. Four trials remain. Use `lock --pick N` to choose the final experiment explicitly.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | events=add · summary=average · slots=local · width=24 | 2,256 | 0.676653 | Yes |
| 2 | events=gated · summary=attention · slots=local · width=10 | 1,151 | 0.868419 | Yes |
| 3 | events=gated · summary=recent · slots=factorized · width=10 | 750 | 0.539192 | No |
| 4 | events=pair · summary=recent · slots=factorized · width=24 | 3,224 | 0.529797 | No |

Run `python -m benchmark.autoresearch show plateau.gr.household` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Equal savings favor better quality. Equal quality on quality tasks favors the smaller model.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | events=add · summary=average · slots=local · width=24 | 2,256 | 0.676653 | Yes |
| **2** ✓ | events=gated · summary=attention · slots=local · width=10 | 1,151 | 0.868419 | Yes |
| 3 | events=gated · summary=recent · slots=factorized · width=10 | 750 | 0.539192 | No |
| 4 | events=pair · summary=recent · slots=factorized · width=24 | 3,224 | 0.529797 | No |
| 5 | events=pair · summary=average · slots=factorized · width=10 | 1,390 | 0.586649 | No |
| 6 | events=cross · summary=recent · slots=local · width=16 | 1,560 | 0.570453 | No |
| 7 | events=gated · summary=recent · slots=shared · width=16 | 640 | 0.585361 | No |
| 8 | events=pair · summary=average · slots=factorized · width=16 | 2,176 | 0.679486 | Yes |

## Held-out result

**Improved** · 1,024 evaluation examples. Trial 2 and the starter were retrained with the same three new seeds.

| Refit | Starter NDCG@10 ↑ | Selected NDCG@10 ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.3578 | 0.736355 | +0.378556 |
| 2 | 0.364421 | 0.74655 | +0.38213 |
| 3 | 0.354815 | 0.684469 | +0.329653 |
| **Mean** | 0.359012 | 0.722458 | **+0.363446** |

Model size changed from 2,256 to 1,151 elements (49.0% saved). The quality gate passed.

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 144 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test NDCG@10 ↑ |
|---|---|---:|---:|
| Starter | events=add · summary=average · slots=local · width=24 | 2,256 | 0.350286 |
| Reference | events=gated · summary=average · slots=shared · width=10 | 430 | 0.380515 |
| Control | Trial 2 | 1,151 | 0.713132 |

These scores come from a private pack drawn after the held-out result above. The control reached **61%** of the reference gain.

[Model and data code](../../../plateau_sequence.py) · [All trials](../../../results/search.jsonl#L79) · [Refits](../../../results/refits.jsonl#L79)

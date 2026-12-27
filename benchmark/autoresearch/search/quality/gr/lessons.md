# How should a course recommender learn which lesson comes next?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Generative retrieval · quality · `search.gr.lessons`

## Experiment

Learners move through numbered lessons in one subject. They also review previous material. Compare sequence summaries for predicting the next subject and lesson number. Predict one group token and one conditional slot from twelve events. Keep the 64-item catalog and use full-catalog scoring.

**Objective** · Maximize NDCG@10.

**Data** · Simulated sessions. A progression through an eight-lesson cycle interrupted by review events.

**Held-out workload** · New students following the same curriculum.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| history | `mean` | `last`, `recurrent` |
| slot | `local` | `shared` |
| width | `24` | `12` |

Run `python -m benchmark.autoresearch show search.gr.lessons` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | history=mean · slot=local · width=24 | 2,184 | 0.526094 | Yes |
| **2** ✓ | history=recurrent · slot=local · width=24 | 5,784 | 0.877896 | Yes |
| 3 | history=last · slot=shared · width=12 | 464 | 0.829513 | Yes |
| 4 | history=mean · slot=local · width=12 | 1,128 | 0.482 | Yes |
| 5 | history=recurrent · slot=shared · width=12 | 1,400 | 0.842118 | Yes |
| 6 | history=last · slot=shared · width=24 | 848 | 0.839264 | Yes |
| 7 | history=mean · slot=shared · width=12 | 464 | 0.504986 | Yes |
| 8 | history=recurrent · slot=local · width=12 | 2,064 | 0.689866 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 2 and the starter were retrained with the same three new seeds.

| Refit | Starter NDCG@10 ↑ | Selected NDCG@10 ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.508994 | 0.87375 | +0.364756 |
| 2 | 0.505726 | 0.898862 | +0.393136 |
| 3 | 0.551216 | 0.884715 | +0.3335 |
| **Mean** | 0.521979 | 0.885776 | **+0.363797** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

[Model and data code](../../../recsys.py) · [All trials](../../../results/search.jsonl#L5) · [Refits](../../../results/refits.jsonl#L5)

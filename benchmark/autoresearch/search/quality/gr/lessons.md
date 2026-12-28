# How should a course recommender learn which lesson comes next?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Generative retrieval · quality · `search.gr.lessons`

## Experiment

Learners move through numbered lessons in one subject. They also review previous material. Compare sequence summaries for predicting the next subject and lesson number. Predict one group token and one conditional slot from twelve events. Keep the 64-item catalog and use full-catalog scoring.

**Objective** · Maximize NDCG@10.

**Data** · Simulated sessions. A progression through an eight-lesson cycle interrupted by review events.

**Held-out workload** · New students following the same curriculum.

Each fit uses 384 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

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
| 1 | history=mean · slot=local · width=24 | 2,184 | 0.650003 | Yes |
| 2 | history=recurrent · slot=local · width=24 | 5,784 | 0.913497 | Yes |
| 3 | history=last · slot=shared · width=12 | 464 | 0.844104 | Yes |
| 4 | history=mean · slot=local · width=12 | 1,128 | 0.58736 | Yes |
| **5** ✓ | history=recurrent · slot=shared · width=12 | 1,400 | 0.916617 | Yes |
| 6 | history=last · slot=shared · width=24 | 848 | 0.841144 | Yes |
| 7 | history=mean · slot=shared · width=12 | 464 | 0.667197 | Yes |
| 8 | history=recurrent · slot=local · width=12 | 2,064 | 0.90533 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 5 and the starter were retrained with the same three new seeds.

| Refit | Starter NDCG@10 ↑ | Selected NDCG@10 ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.639462 | 0.914363 | +0.274901 |
| 2 | 0.635462 | 0.897778 | +0.262316 |
| 3 | 0.659599 | 0.908451 | +0.248852 |
| **Mean** | 0.644841 | 0.906864 | **+0.262023** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 12 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test NDCG@10 ↑ |
|---|---|---:|---:|
| Starter | history=mean · slot=local · width=24 | 2,184 | 0.644841 |
| Reference | history=recurrent · slot=shared · width=24 | 4,448 | 0.912934 |
| Control | Trial 5 | 1,400 | 0.906864 |

The control reached **98%** of the reference gain.

[Model and data code](../../../search.py) · [All trials](../../../results/search.jsonl#L5) · [Refits](../../../results/refits.jsonl#L5)

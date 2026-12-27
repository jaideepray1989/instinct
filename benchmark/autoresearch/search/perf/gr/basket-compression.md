# How small can a decoder for repeat grocery orders be?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Generative retrieval · perf · `search.gr.basket-compression`

## Experiment

A grocery customer orders different products but tends to favor a department and pack size. Choose a compact history representation and decide whether to share size predictors across departments. Predict one group token and one conditional slot from twelve events. Keep the 64-item catalog and use full-catalog scoring.

**Objective** · Minimize model elements. Mean NDCG@10 may worsen by at most 0.02 absolute against the paired starter.

**Data** · Simulated sessions. Department and pack preferences with occasional independent substitutions.

**Held-out workload** · Independent orders from the same preference distribution.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| history | `mean` | `last`, `attention` |
| slot | `local` | `shared` |
| width | `24` | `12` |

Run `python -m benchmark.autoresearch show search.gr.basket-compression` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | history=mean · slot=local · width=24 | 2,184 | 0.86075 | Yes |
| 2 | history=attention · slot=local · width=12 | 1,297 | 0.7156 | No |
| 3 | history=mean · slot=local · width=12 | 1,128 | 0.724689 | No |
| 4 | history=last · slot=local · width=24 | 2,184 | 0.349831 | No |
| 5 | history=last · slot=shared · width=12 | 464 | 0.355606 | No |
| **6** ✓ | history=mean · slot=shared · width=24 | 848 | 0.875725 | Yes |
| 7 | history=mean · slot=shared · width=12 | 464 | 0.780915 | No |
| 8 | history=attention · slot=shared · width=24 | 1,473 | 0.871889 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 6 and the starter were retrained with the same three new seeds.

| Refit | Starter NDCG@10 ↑ | Selected NDCG@10 ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.88123 | 0.8945 | +0.0132697 |
| 2 | 0.879452 | 0.896008 | +0.0165556 |
| 3 | 0.885199 | 0.894581 | +0.00938183 |
| **Mean** | 0.88196 | 0.895029 | **+0.0130691** |

Model size changed from 2,184 to 848 elements (61.2% saved). The quality gate passed.

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

[Model and data code](../../../recsys.py) · [All trials](../../../results/search.jsonl#L4) · [Refits](../../../results/refits.jsonl#L4)

# How should a product decoder use a shopper’s category query?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Generative retrieval · quality · `transfer.gr.query-history`

## Experiment

A search specifies a category. The shopper tends to buy a different brand within each category. Use the request and their past purchases to predict the next category and brand. Predict one group token and one conditional slot from twelve events. Keep the 64-item catalog and use full-catalog scoring.

**Objective** · Maximize NDCG@10.

**Data** · Simulated sessions. One preferred brand per user and category with intermittent alternative purchases.

**Held-out workload** · More categories compete for space in the history.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| history | `mean` | `query`, `attention` |
| slot | `local` | `shared` |
| width | `24` | `12` |

Run `python -m benchmark.autoresearch show transfer.gr.query-history` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | history=mean · slot=local · width=24 | 2,376 | 0.632568 | Yes |
| 2 | history=attention · slot=local · width=12 | 1,393 | 0.587695 | Yes |
| **3** ✓ | history=query · slot=local · width=24 | 2,376 | 0.888242 | Yes |
| 4 | history=mean · slot=local · width=12 | 1,224 | 0.559578 | Yes |
| 5 | history=query · slot=shared · width=12 | 560 | 0.875055 | Yes |
| 6 | history=attention · slot=shared · width=12 | 729 | 0.589652 | Yes |
| 7 | history=attention · slot=shared · width=24 | 1,665 | 0.766304 | Yes |
| 8 | history=attention · slot=local · width=24 | 3,001 | 0.67091 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 3 and the starter were retrained with the same three new seeds.

| Refit | Starter NDCG@10 ↑ | Selected NDCG@10 ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.547612 | 0.803407 | +0.255795 |
| 2 | 0.555362 | 0.818383 | +0.26302 |
| 3 | 0.551197 | 0.820588 | +0.26939 |
| **Mean** | 0.551391 | 0.814126 | **+0.262735** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 12 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test NDCG@10 ↑ |
|---|---|---:|---:|
| Starter | history=mean · slot=local · width=24 | 2,376 | 0.562858 |
| Reference | history=query · slot=shared · width=24 | 1,040 | 0.846034 |
| Control | Trial 3 | 2,376 | 0.846315 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../recsys.py) · [All trials](../../../results/search.jsonl#L30) · [Refits](../../../results/refits.jsonl#L30)

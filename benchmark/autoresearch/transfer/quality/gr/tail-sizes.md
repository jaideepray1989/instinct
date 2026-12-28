# How should a fashion decoder generalize to uncommon size combinations?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Generative retrieval · quality · `transfer.gr.tail-sizes`

## Experiment

A customer’s history signals both garment type and size. Many garment types have only a few common sizes in the training catalog. Compare how much information to share across item codes. Predict one group token and one conditional slot from twelve events. Keep the 64-item catalog and use full-catalog scoring.

**Objective** · Maximize NDCG@10.

**Data** · Simulated sessions. Correlated garment and size choices observed through noisy purchase histories.

**Held-out workload** · Previously rare garment and size combinations make up more orders.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| history | `mean` | `last-three`, `recurrent` |
| slot | `local` | `shared` |
| width | `24` | `12` |

Run `python -m benchmark.autoresearch show transfer.gr.tail-sizes` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | history=mean · slot=local · width=24 | 2,184 | 0.888717 | Yes |
| 2 | history=mean · slot=shared · width=12 | 464 | 0.89796 | Yes |
| **3** ✓ | history=mean · slot=shared · width=24 | 848 | 0.922711 | Yes |
| 4 | history=mean · slot=local · width=12 | 1,128 | 0.867107 | Yes |
| 5 | history=last-three · slot=shared · width=24 | 848 | 0.830657 | Yes |
| 6 | history=last-three · slot=local · width=24 | 2,184 | 0.81879 | Yes |
| 7 | history=recurrent · slot=shared · width=12 | 1,400 | 0.832407 | Yes |
| 8 | history=recurrent · slot=local · width=24 | 5,784 | 0.870221 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 3 and the starter were retrained with the same three new seeds.

| Refit | Starter NDCG@10 ↑ | Selected NDCG@10 ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.638152 | 0.841637 | +0.203485 |
| 2 | 0.645266 | 0.838727 | +0.19346 |
| 3 | 0.659441 | 0.837515 | +0.178074 |
| **Mean** | 0.64762 | 0.839293 | **+0.191673** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 12 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test NDCG@10 ↑ |
|---|---|---:|---:|
| Starter | history=mean · slot=local · width=24 | 2,184 | 0.660436 |
| Reference | history=mean · slot=shared · width=24 | 848 | 0.845835 |
| Control | Trial 3 | 848 | 0.845835 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../recsys.py) · [All trials](../../../results/search.jsonl#L32) · [Refits](../../../results/refits.jsonl#L32)

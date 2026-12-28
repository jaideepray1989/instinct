# How can one decoder use two stores with different item codes?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Generative retrieval · quality · `transfer.gr.cross-store`

## Experiment

Two storefronts sell related products under separate numbering conventions. A store tag is available for every interaction. Recommend for the first storefront. Predict one group token and one conditional slot from twelve events. Keep the 64-item catalog and use full-catalog scoring.

**Objective** · Maximize NDCG@10.

**Data** · Simulated sessions. The other store reverses the within-category item numbering. Customers use both stores.

**Held-out workload** · The secondary store contributes a larger share of the history.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| history | `mean` | `store`, `attention` |
| slot | `local` | `shared` |
| width | `24` | `12` |

[Example architecture](../../../configs/examples/transfer.gr.cross-store.json) · [How to submit a JSON configuration](../../../configs/README.md#propose-a-model)

Run `python -m benchmark.autoresearch show transfer.gr.cross-store` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | history=mean · slot=local · width=24 | 2,376 | 0.751111 | Yes |
| 2 | history=attention · slot=local · width=24 | 3,001 | 0.860522 | Yes |
| 3 | history=attention · slot=shared · width=24 | 1,665 | 0.882334 | Yes |
| 4 | history=mean · slot=shared · width=12 | 560 | 0.752179 | Yes |
| **5** ✓ | history=store · slot=shared · width=24 | 1,232 | 0.920228 | Yes |
| 6 | history=mean · slot=shared · width=24 | 1,040 | 0.772781 | Yes |
| 7 | history=attention · slot=shared · width=12 | 729 | 0.852412 | Yes |
| 8 | history=attention · slot=local · width=12 | 1,393 | 0.773253 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 5 and the starter were retrained with the same three new seeds.

| Refit | Starter NDCG@10 ↑ | Selected NDCG@10 ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.67436 | 0.893445 | +0.219085 |
| 2 | 0.690602 | 0.890656 | +0.200054 |
| 3 | 0.703238 | 0.899538 | +0.1963 |
| **Mean** | 0.6894 | 0.894547 | **+0.205146** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 12 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test NDCG@10 ↑ |
|---|---|---:|---:|
| Starter | history=mean · slot=local · width=24 | 2,376 | 0.687359 |
| Reference | history=store · slot=shared · width=24 | 1,232 | 0.917565 |
| Control | Trial 5 | 1,232 | 0.917565 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../recsys.py) · [All trials](../../../results/search.jsonl#L28) · [Refits](../../../results/refits.jsonl#L28)

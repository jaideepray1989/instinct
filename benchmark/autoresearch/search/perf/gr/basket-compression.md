# How small can a decoder for repeat grocery orders be?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Generative retrieval · perf · `search.gr.basket-compression`

## Experiment

A grocery customer orders different products but tends to favor a department and pack size. Choose a compact history representation and decide whether to share size predictors across departments. Predict one group token and one conditional slot from twelve events. Keep the 64-item catalog and use full-catalog scoring. The counts option adds how often each department and size occurred to the decoder's scores.

**Objective** · Minimize model elements. Mean NDCG@10 may worsen by at most 0.02 absolute against the paired starter.

**Data** · Simulated sessions. Department and pack preferences with occasional independent substitutions.

**Held-out workload** · Independent orders from the same preference distribution.

Each fit uses 384 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| history | `mean` | `last`, `attention` |
| slot | `local` | `shared` |
| width | `24` | `12`, `4` |
| copy | `none` | `counts` |

Run `python -m benchmark.autoresearch show search.gr.basket-compression` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | history=mean · slot=local · width=24 · copy=none | 2,184 | 0.880223 | Yes |
| 2 | history=attention · slot=shared · width=12 · copy=counts | 635 | 0.887111 | Yes |
| 3 | history=mean · slot=local · width=24 · copy=counts | 2,186 | 0.884514 | Yes |
| 4 | history=last · slot=local · width=12 · copy=none | 1,128 | 0.355783 | No |
| 5 | history=attention · slot=local · width=24 · copy=counts | 2,811 | 0.882454 | Yes |
| **6** ✓ | history=mean · slot=local · width=4 · copy=counts | 426 | 0.890558 | Yes |
| 7 | history=mean · slot=shared · width=4 · copy=none | 208 | 0.628778 | No |
| 8 | history=attention · slot=shared · width=4 · copy=none | 233 | 0.621846 | No |

## Held-out result

**Improved** · 512 evaluation examples. Trial 6 and the starter were retrained with the same three new seeds.

| Refit | Starter NDCG@10 ↑ | Selected NDCG@10 ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.894833 | 0.90307 | +0.00823732 |
| 2 | 0.8927 | 0.904301 | +0.0116013 |
| 3 | 0.889967 | 0.9064 | +0.0164321 |
| **Mean** | 0.8925 | 0.90459 | **+0.0120902** |

Model size changed from 2,184 to 426 elements (80.5% saved). The quality gate passed.

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 36 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test NDCG@10 ↑ |
|---|---|---:|---:|
| Starter | history=mean · slot=local · width=24 · copy=none | 2,184 | 0.8925 |
| Reference | history=mean · slot=shared · width=4 · copy=counts | 210 | 0.907776 |
| Control | Trial 6 | 426 | 0.90459 |

The control reached **89%** of the reference gain.

[Model and data code](../../../search.py) · [All trials](../../../results/search.jsonl#L4) · [Refits](../../../results/refits.jsonl#L4)

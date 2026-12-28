# Which recent podcast is a listener likely to replay?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Generative retrieval · quality · `transfer.gr.replay`

## Experiment

Listeners often revisit a particular episode among otherwise varied plays. Past episodes remain eligible for recommendation. Choose how to summarize repeated listens. Predict one group token and one conditional slot from twelve events. Keep the 64-item catalog and use full-catalog scoring.

**Objective** · Maximize NDCG@10.

**Data** · Simulated sessions. One favorite episode recurs at random positions among exploratory plays.

**Held-out workload** · Shorter repeat runs make favorite episodes harder to identify.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| history | `mean` | `frequency`, `last` |
| slot | `local` | `shared` |
| width | `24` | `12` |

Run `python -m benchmark.autoresearch show transfer.gr.replay` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | history=mean · slot=local · width=24 | 2,184 | 0.837284 | Yes |
| 2 | history=mean · slot=shared · width=12 | 464 | 0.721557 | Yes |
| 3 | history=last · slot=local · width=24 | 2,184 | 0.384468 | Yes |
| 4 | history=frequency · slot=shared · width=12 | 464 | 0.856391 | Yes |
| 5 | history=mean · slot=local · width=12 | 1,128 | 0.66637 | Yes |
| **6** ✓ | history=frequency · slot=local · width=24 | 2,184 | 0.891316 | Yes |
| 7 | history=frequency · slot=local · width=12 | 1,128 | 0.844345 | Yes |
| 8 | history=last · slot=shared · width=12 | 464 | 0.398991 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 6 and the starter were retrained with the same three new seeds.

| Refit | Starter NDCG@10 ↑ | Selected NDCG@10 ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.652532 | 0.789269 | +0.136737 |
| 2 | 0.664575 | 0.793596 | +0.129021 |
| 3 | 0.676599 | 0.803335 | +0.126737 |
| **Mean** | 0.664569 | 0.7954 | **+0.130832** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 12 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test NDCG@10 ↑ |
|---|---|---:|---:|
| Starter | history=mean · slot=local · width=24 | 2,184 | 0.660868 |
| Reference | history=frequency · slot=local · width=24 | 2,184 | 0.798319 |
| Control | Trial 6 | 2,184 | 0.798319 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../recsys.py) · [All trials](../../../results/search.jsonl#L31) · [Refits](../../../results/refits.jsonl#L31)

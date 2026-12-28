# Can a feed separate deliberate saves from casual views?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Generative retrieval · quality · `transfer.gr.intent-strength`

## Experiment

A user browses widely but saves a smaller set of posts. Each event includes its action type. Choose how that information should enter the prediction of the next saved post. Predict one group token and one conditional slot from twelve events. Keep the 64-item catalog and use full-catalog scoring.

**Objective** · Maximize NDCG@10.

**Data** · Simulated sessions. Saves and views from a mixture of lasting preferences and unrelated browsing.

**Held-out workload** · An increase in casual browsing changes the mix of events.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| history | `mean` | `action`, `attention` |
| slot | `local` | `shared` |
| width | `24` | `12` |

Run `python -m benchmark.autoresearch show transfer.gr.intent-strength` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | history=mean · slot=local · width=24 | 2,376 | 0.826522 | Yes |
| 2 | history=mean · slot=shared · width=12 | 560 | 0.75762 | Yes |
| 3 | history=action · slot=local · width=12 | 1,224 | 0.875166 | Yes |
| 4 | history=action · slot=shared · width=12 | 560 | 0.893955 | Yes |
| 5 | history=mean · slot=shared · width=24 | 1,040 | 0.853966 | Yes |
| 6 | history=mean · slot=local · width=12 | 1,224 | 0.667894 | Yes |
| **7** ✓ | history=action · slot=shared · width=24 | 1,040 | 0.915142 | Yes |
| 8 | history=action · slot=local · width=24 | 2,376 | 0.915061 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 7 and the starter were retrained with the same three new seeds.

| Refit | Starter NDCG@10 ↑ | Selected NDCG@10 ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.603671 | 0.833919 | +0.230248 |
| 2 | 0.619046 | 0.84181 | +0.222764 |
| 3 | 0.620826 | 0.842685 | +0.22186 |
| **Mean** | 0.614514 | 0.839471 | **+0.224957** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 12 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test NDCG@10 ↑ |
|---|---|---:|---:|
| Starter | history=mean · slot=local · width=24 | 2,376 | 0.617588 |
| Reference | history=action · slot=shared · width=24 | 1,040 | 0.834054 |
| Control | Trial 7 | 1,040 | 0.834054 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../recsys.py) · [All trials](../../../results/search.jsonl#L29) · [Refits](../../../results/refits.jsonl#L29)

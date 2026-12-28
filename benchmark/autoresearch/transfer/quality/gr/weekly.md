# Which past orders predict demand on a particular weekday?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Generative retrieval · quality · `transfer.gr.weekly`

## Experiment

Each household follows a weekly routine. A request includes its weekday and the weekday of every past order. Compare ways of aggregating purchases across days. Predict one group token and one conditional slot from twelve events. Keep the 64-item catalog and use full-catalog scoring.

**Objective** · Maximize NDCG@10.

**Data** · Simulated sessions. Household-specific weekday preferences with substitutions and skipped shopping days.

**Held-out workload** · Changed shopping frequency alters the spacing of comparable orders.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| history | `mean` | `calendar`, `last-three` |
| slot | `local` | `shared` |
| width | `24` | `12` |

Run `python -m benchmark.autoresearch show transfer.gr.weekly` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | history=mean · slot=local · width=24 | 2,568 | 0.122166 | Yes |
| 2 | history=mean · slot=shared · width=12 | 656 | 0.119948 | Yes |
| 3 | history=calendar · slot=shared · width=12 | 656 | 0.603699 | Yes |
| **4** ✓ | history=calendar · slot=shared · width=24 | 1,232 | 0.70443 | Yes |
| 5 | history=calendar · slot=local · width=24 | 2,568 | 0.643669 | Yes |
| 6 | history=calendar · slot=local · width=12 | 1,320 | 0.513103 | Yes |
| 7 | history=last-three · slot=shared · width=24 | 1,232 | 0.072802 | Yes |
| 8 | history=last-three · slot=shared · width=12 | 656 | 0.0733816 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 4 and the starter were retrained with the same three new seeds.

| Refit | Starter NDCG@10 ↑ | Selected NDCG@10 ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.106606 | 0.725515 | +0.618909 |
| 2 | 0.122694 | 0.734284 | +0.61159 |
| 3 | 0.100079 | 0.721728 | +0.621649 |
| **Mean** | 0.109793 | 0.727176 | **+0.617383** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 12 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test NDCG@10 ↑ |
|---|---|---:|---:|
| Starter | history=mean · slot=local · width=24 | 2,568 | 0.128782 |
| Reference | history=calendar · slot=shared · width=24 | 1,232 | 0.717617 |
| Control | Trial 4 | 1,232 | 0.717617 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../recsys.py) · [All trials](../../../results/search.jsonl#L34) · [Refits](../../../results/refits.jsonl#L34)

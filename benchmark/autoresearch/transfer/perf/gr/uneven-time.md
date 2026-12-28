# Can a compact decoder handle long gaps between store visits?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Generative retrieval · perf · `transfer.gr.uneven-time`

## Experiment

The last twelve visits may span days or months. The current shopping need is temporary. Each event includes its age in days. Choose a small decoder that retains ranking quality. Predict one group token and one conditional slot from twelve events. Keep the 64-item catalog and use full-catalog scoring.

**Objective** · Minimize model elements. Mean NDCG@10 may worsen by at most 0.02 absolute against the paired starter.

**Data** · Simulated sessions. Independent inter-visit gaps and a short-lived shopping need superimposed on older activity.

**Held-out workload** · The distribution of time between visits changes.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| history | `mean` | `elapsed`, `last-three` |
| slot | `local` | `shared` |
| width | `24` | `12` |

Run `python -m benchmark.autoresearch show transfer.gr.uneven-time` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | history=mean · slot=local · width=24 | 2,208 | 0.560097 | Yes |
| 2 | history=elapsed · slot=shared · width=24 | 872 | 0.762938 | Yes |
| **3** ✓ | history=last-three · slot=shared · width=12 | 476 | 0.615685 | Yes |
| 4 | history=last-three · slot=local · width=12 | 1,140 | 0.568791 | Yes |
| 5 | history=mean · slot=local · width=12 | 1,140 | 0.379033 | No |
| 6 | history=mean · slot=shared · width=12 | 476 | 0.475531 | No |
| 7 | history=mean · slot=shared · width=24 | 872 | 0.624594 | Yes |
| 8 | history=elapsed · slot=local · width=24 | 2,208 | 0.753895 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 3 and the starter were retrained with the same three new seeds.

| Refit | Starter NDCG@10 ↑ | Selected NDCG@10 ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.31965 | 0.498967 | +0.179317 |
| 2 | 0.313238 | 0.523017 | +0.209779 |
| 3 | 0.331966 | 0.513868 | +0.181902 |
| **Mean** | 0.321618 | 0.511951 | **+0.190333** |

Model size changed from 2,208 to 476 elements (78.4% saved). The quality gate passed.

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 12 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test NDCG@10 ↑ |
|---|---|---:|---:|
| Starter | history=mean · slot=local · width=24 | 2,208 | 0.310174 |
| Reference | history=elapsed · slot=shared · width=12 | 476 | 0.553328 |
| Control | Trial 3 | 476 | 0.482375 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../recsys.py) · [All trials](../../../results/search.jsonl#L33) · [Refits](../../../results/refits.jsonl#L33)

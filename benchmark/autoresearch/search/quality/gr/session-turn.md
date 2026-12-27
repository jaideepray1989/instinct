# How quickly should a music decoder adapt to a new listening session?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Generative retrieval · quality · `search.gr.session-turn`

## Experiment

A listener changes playlists mid-session. Some songs are exploratory plays. Decide how much earlier listening to retain when predicting the next genre and artist. Predict one group token and one conditional slot from twelve events. Keep the 64-item catalog and use full-catalog scoring.

**Objective** · Maximize NDCG@10.

**Data** · Simulated sessions. Two consecutive noisy preference regimes per user, with a late switch.

**Held-out workload** · Fresh listeners with the same switch pattern.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| history | `mean` | `last-three`, `attention` |
| slot | `local` | `shared` |
| width | `24` | `12` |

Run `python -m benchmark.autoresearch show search.gr.session-turn` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | history=mean · slot=local · width=24 | 2,184 | 0.17 | Yes |
| 2 | history=mean · slot=shared · width=12 | 464 | 0.162226 | Yes |
| **3** ✓ | history=last-three · slot=local · width=12 | 1,128 | 0.800972 | Yes |
| 4 | history=attention · slot=local · width=24 | 2,809 | 0.316963 | Yes |
| 5 | history=mean · slot=shared · width=24 | 848 | 0.172198 | Yes |
| 6 | history=attention · slot=shared · width=24 | 1,473 | 0.330273 | Yes |
| 7 | history=attention · slot=shared · width=12 | 633 | 0.283536 | Yes |
| 8 | history=attention · slot=local · width=12 | 1,297 | 0.267233 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 3 and the starter were retrained with the same three new seeds.

| Refit | Starter NDCG@10 ↑ | Selected NDCG@10 ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.155591 | 0.773407 | +0.617816 |
| 2 | 0.160993 | 0.793178 | +0.632186 |
| 3 | 0.176652 | 0.77391 | +0.597257 |
| **Mean** | 0.164412 | 0.780165 | **+0.615753** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

[Model and data code](../../../recsys.py) · [All trials](../../../results/search.jsonl#L6) · [Refits](../../../results/refits.jsonl#L6)

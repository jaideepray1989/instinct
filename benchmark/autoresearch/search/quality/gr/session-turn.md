# How quickly should a music decoder adapt to a new listening session?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Generative retrieval · quality · `search.gr.session-turn`

## Experiment

A listener changes playlists mid-session. Some songs are exploratory plays. Decide how much earlier listening to retain when predicting the next genre and artist. Predict one group token and one conditional slot from twelve events. Keep the 64-item catalog and use full-catalog scoring. The counts option adds how often each genre and artist occurred to the decoder's scores.

**Objective** · Maximize NDCG@10.

**Data** · Simulated sessions. Two consecutive noisy preference regimes per user, with a late switch.

**Held-out workload** · Fresh listeners with the same switch pattern.

Each fit uses 384 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| history | `mean` | `last-three`, `attention` |
| slot | `local` | `shared` |
| width | `24` | `12` |
| copy | `none` | `counts` |

Run `python -m benchmark.autoresearch show search.gr.session-turn` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | history=mean · slot=local · width=24 · copy=none | 2,184 | 0.178246 | Yes |
| 2 | history=mean · slot=shared · width=24 · copy=counts | 850 | 0.17928 | Yes |
| 3 | history=last-three · slot=local · width=24 · copy=counts | 2,186 | 0.879272 | Yes |
| 4 | history=attention · slot=local · width=12 · copy=counts | 1,299 | 0.332194 | Yes |
| **5** ✓ | history=last-three · slot=shared · width=12 · copy=counts | 466 | 0.883313 | Yes |
| 6 | history=mean · slot=shared · width=24 · copy=none | 848 | 0.177837 | Yes |
| 7 | history=attention · slot=shared · width=12 · copy=none | 633 | 0.318218 | Yes |
| 8 | history=last-three · slot=local · width=24 · copy=none | 2,184 | 0.879791 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 5 and the starter were retrained with the same three new seeds.

| Refit | Starter NDCG@10 ↑ | Selected NDCG@10 ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.179377 | 0.854542 | +0.675166 |
| 2 | 0.176206 | 0.860475 | +0.684269 |
| 3 | 0.171166 | 0.858825 | +0.687659 |
| **Mean** | 0.175583 | 0.857947 | **+0.682365** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 24 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test NDCG@10 ↑ |
|---|---|---:|---:|
| Starter | history=mean · slot=local · width=24 · copy=none | 2,184 | 0.175583 |
| Reference | history=last-three · slot=shared · width=12 · copy=counts | 466 | 0.857947 |
| Control | Trial 5 | 466 | 0.857947 |

The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../search.py) · [All trials](../../../results/search.jsonl#L6) · [Refits](../../../results/refits.jsonl#L6)

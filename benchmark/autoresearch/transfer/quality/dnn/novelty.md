# How should a news ranker handle near-duplicate stories?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Neural ranking and ads · quality · `transfer.dnn.novelty`

## Experiment

Each story has a three-dimensional topic vector and a personal relevance estimate. The slate may include several stories covering one event. Readers value distinct coverage. Score the same sixteen candidates with a shared neural network.

**Objective** · Maximize NDCG@10.

**Data** · Simulated choice data. A mixture of independent stories and noisy versions of one event with diminishing novelty.

**Held-out workload** · More stories originate from the same event.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| features | `raw` | `centroid`, `neighbors` |
| width | `32` | `16`, `8` |

Run `python -m benchmark.autoresearch show transfer.dnn.novelty` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | features=raw · width=32 | 193 | 0.628265 | Yes |
| 2 | features=raw · width=8 | 49 | 0.62597 | Yes |
| 3 | features=raw · width=16 | 97 | 0.629846 | Yes |
| 4 | features=centroid · width=32 | 225 | 0.642986 | Yes |
| 5 | features=neighbors · width=32 | 225 | 0.69312 | Yes |
| **6** ✓ | features=neighbors · width=16 | 113 | 0.694485 | Yes |
| 7 | features=neighbors · width=8 | 57 | 0.691456 | Yes |
| 8 | features=centroid · width=16 | 113 | 0.636522 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 6 and the starter were retrained with the same three new seeds.

| Refit | Starter NDCG@10 ↑ | Selected NDCG@10 ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.570292 | 0.720954 | +0.150662 |
| 2 | 0.571969 | 0.722802 | +0.150833 |
| 3 | 0.568627 | 0.723596 | +0.154969 |
| **Mean** | 0.570296 | 0.722451 | **+0.152155** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 9 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test NDCG@10 ↑ |
|---|---|---:|---:|
| Starter | features=raw · width=32 | 193 | 0.579781 |
| Reference | features=neighbors · width=16 | 113 | 0.712164 |
| Control | Trial 6 | 113 | 0.712164 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../recsys.py) · [All trials](../../../results/search.jsonl#L24) · [Refits](../../../results/refits.jsonl#L24)

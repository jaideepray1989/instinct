# How can a product ranker generalize beyond a promotional campaign?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Neural ranking and ads · quality · `transfer.dnn.promotion`

## Experiment

Two relevance measurements and a promotion score are available for each product. Campaign targeting favored products the customer already liked during training. Decide how much access to give the network to this signal. Score the same sixteen candidates with a shared neural network.

**Objective** · Maximize NDCG@10.

**Data** · Simulated choice data. Two noisy readings of purchase intent plus a placement signal correlated with intent at training time.

**Held-out workload** · A new promotion policy changes which products receive prominent placement.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| features | `raw` | `organic`, `drop-promo` |
| width | `32` | `16`, `8` |

Run `python -m benchmark.autoresearch show transfer.dnn.promotion` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| **1** ✓ | features=raw · width=32 | 161 | 0.706414 | Yes |
| 2 | features=drop-promo · width=8 | 41 | 0.691793 | Yes |
| 3 | features=raw · width=8 | 41 | 0.704499 | Yes |
| 4 | features=organic · width=8 | 33 | 0.686001 | Yes |
| 5 | features=drop-promo · width=16 | 81 | 0.690845 | Yes |
| 6 | features=raw · width=16 | 81 | 0.705068 | Yes |
| 7 | features=drop-promo · width=32 | 161 | 0.687147 | Yes |
| 8 | features=organic · width=32 | 129 | 0.686476 | Yes |

## Held-out result

**Starter retained** · 512 evaluation examples. The unchanged starter is the selected model, so each fit is reused.

| Refit | Starter NDCG@10 ↑ | Selected NDCG@10 ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.642501 | 0.642501 | +0 |
| 2 | 0.605259 | 0.605259 | +0 |
| 3 | 0.601074 | 0.601074 | +0 |
| **Mean** | 0.616278 | 0.616278 | **+0** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 9 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test NDCG@10 ↑ |
|---|---|---:|---:|
| Starter | features=raw · width=32 | 161 | 0.626212 |
| Reference | features=raw · width=32 | 161 | 0.626212 |
| Control | Trial 1 | 161 | 0.626212 |

These scores come from a private pack drawn after the held-out result above. The reference has no practical gain on this test set, so no share is reported.

[Model and data code](../../../recsys.py) · [All trials](../../../results/search.jsonl#L26) · [Refits](../../../results/refits.jsonl#L26)

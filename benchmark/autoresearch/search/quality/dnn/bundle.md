# Which interactions help a store recommend compatible accessories?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Neural ranking and ads · quality · `search.dnn.bundle`

## Experiment

A shopper has selected a device. Both devices and accessories have six compatibility coordinates. Choose how to represent the relationship between each pair. Score the same sixteen candidates with a shared neural network.

**Objective** · Maximize NDCG@10.

**Data** · Simulated choice data. Device and accessory features with choice probabilities driven by compatibility.

**Held-out workload** · New device and accessory combinations.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| features | `raw` | `products`, `gaps` |
| width | `32` | `16`, `8` |

Run `python -m benchmark.autoresearch show search.dnn.bundle` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | features=raw · width=32 | 449 | 0.719581 | Yes |
| 2 | features=gaps · width=8 | 161 | 0.741469 | Yes |
| 3 | features=products · width=16 | 321 | 0.67585 | Yes |
| 4 | features=raw · width=16 | 225 | 0.674097 | Yes |
| 5 | features=products · width=32 | 641 | 0.721855 | Yes |
| **6** ✓ | features=gaps · width=32 | 641 | 0.745331 | Yes |
| 7 | features=raw · width=8 | 113 | 0.610221 | Yes |
| 8 | features=gaps · width=16 | 321 | 0.743515 | Yes |

## Held-out result

**Regressed** · 512 evaluation examples. Trial 6 and the starter were retrained with the same three new seeds.

| Refit | Starter NDCG@10 ↑ | Selected NDCG@10 ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.713854 | 0.715966 | +0.00211141 |
| 2 | 0.721238 | 0.714523 | -0.00671479 |
| 3 | 0.726689 | 0.71687 | -0.00981834 |
| **Mean** | 0.720594 | 0.715786 | **-0.00480724** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

[Model and data code](../../../recsys.py) · [All trials](../../../results/search.jsonl#L2) · [Refits](../../../results/refits.jsonl#L2)

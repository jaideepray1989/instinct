# Which interactions help a store recommend compatible accessories?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Neural ranking and ads · quality · `search.dnn.bundle`

## Experiment

A shopper has selected a device. Both devices and accessories have six compatibility coordinates. Choose how to represent the relationship between each pair. Score the same sixteen candidates with a shared neural network. The distance option learns a projection of the coordinate gaps and passes on only its length.

**Objective** · Maximize NDCG@10.

**Data** · Simulated choice data. Device and accessory features with choice probabilities driven by compatibility.

**Held-out workload** · New device and accessory combinations.

Each fit uses 384 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| features | `raw` | `products`, `gaps`, `squares`, `distance` |
| width | `32` | `16`, `8` |

Run `python -m benchmark.autoresearch show search.dnn.bundle` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | features=raw · width=32 | 449 | 0.765829 | Yes |
| 2 | features=gaps · width=8 | 161 | 0.741464 | Yes |
| 3 | features=gaps · width=16 | 321 | 0.749216 | Yes |
| 4 | features=raw · width=16 | 225 | 0.763278 | Yes |
| 5 | features=products · width=8 | 161 | 0.679411 | Yes |
| 6 | features=raw · width=8 | 113 | 0.700269 | Yes |
| **7** ✓ | features=squares · width=8 | 65 | 0.771827 | Yes |
| 8 | features=squares · width=16 | 129 | 0.770059 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 7 and the starter were retrained with the same three new seeds.

| Refit | Starter NDCG@10 ↑ | Selected NDCG@10 ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.727283 | 0.740807 | +0.0135248 |
| 2 | 0.735284 | 0.739255 | +0.00397097 |
| 3 | 0.735725 | 0.737172 | +0.00144689 |
| **Mean** | 0.732764 | 0.739078 | **+0.00631423** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 15 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test NDCG@10 ↑ |
|---|---|---:|---:|
| Starter | features=raw · width=32 | 449 | 0.732764 |
| Reference | features=squares · width=8 | 65 | 0.739078 |
| Control | Trial 7 | 65 | 0.739078 |

The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../search.py) · [All trials](../../../results/search.jsonl#L2) · [Refits](../../../results/refits.jsonl#L2)

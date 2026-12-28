# How should a model link a basket to complementary products?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Neural ranking and ads · quality · `transfer.dnn.complements`

## Experiment

A shopper’s basket and potential additions have separate four-coordinate descriptions. An attribute of the basket can make a different attribute of an addition valuable. Choose how the ranker should combine both sets of attributes. Score the same sixteen candidates with a shared neural network.

**Objective** · Maximize NDCG@10.

**Data** · Simulated choice data. Complementary demand via a fixed interaction matrix between basket and product fields.

**Held-out workload** · Baskets shift toward a different distribution of attributes.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| features | `raw` | `products`, `outer` |
| width | `32` | `16`, `8` |

Run `python -m benchmark.autoresearch show transfer.dnn.complements` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | features=raw · width=32 | 321 | 0.644652 | Yes |
| 2 | features=outer · width=32 | 833 | 0.662989 | Yes |
| 3 | features=raw · width=8 | 81 | 0.564738 | Yes |
| 4 | features=raw · width=16 | 161 | 0.607752 | Yes |
| 5 | features=products · width=16 | 225 | 0.60637 | Yes |
| 6 | features=products · width=8 | 113 | 0.569869 | Yes |
| 7 | features=products · width=32 | 449 | 0.629135 | Yes |
| **8** ✓ | features=outer · width=16 | 417 | 0.665477 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 8 and the starter were retrained with the same three new seeds.

| Refit | Starter NDCG@10 ↑ | Selected NDCG@10 ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.699638 | 0.728708 | +0.0290703 |
| 2 | 0.709038 | 0.719033 | +0.00999578 |
| 3 | 0.716861 | 0.722589 | +0.00572815 |
| **Mean** | 0.708512 | 0.723444 | **+0.0149314** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 9 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test NDCG@10 ↑ |
|---|---|---:|---:|
| Starter | features=raw · width=32 | 321 | 0.695141 |
| Reference | features=outer · width=8 | 209 | 0.709411 |
| Control | Trial 8 | 417 | 0.706248 |

These scores come from a private pack drawn after the held-out result above. The control reached **78%** of the reference gain.

[Model and data code](../../../recsys.py) · [All trials](../../../results/search.jsonl#L21) · [Refits](../../../results/refits.jsonl#L21)

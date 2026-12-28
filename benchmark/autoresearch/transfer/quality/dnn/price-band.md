# How should a ranker represent an offer relative to a shopper’s budget?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Neural ranking and ads · quality · `transfer.dnn.price-band`

## Experiment

Travelers choose among hotel offers. Each option has a price and a quality estimate. The shopper’s usual nightly spend accompanies every offer. Price sensitivity can differ above and below that amount. Score the same sixteen candidates with a shared neural network.

**Objective** · Maximize NDCG@10.

**Data** · Simulated choice data. Noisy utility with asymmetric price mismatch penalties and continuous quality scores.

**Held-out workload** · A market with higher prices and budgets.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| features | `raw` | `price-gap`, `over-budget` |
| width | `32` | `16`, `8` |

Run `python -m benchmark.autoresearch show transfer.dnn.price-band` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | features=raw · width=32 | 161 | 0.601445 | Yes |
| 2 | features=raw · width=16 | 81 | 0.59836 | Yes |
| 3 | features=price-gap · width=8 | 49 | 0.663866 | Yes |
| 4 | features=over-budget · width=16 | 97 | 0.678751 | Yes |
| 5 | features=raw · width=8 | 41 | 0.597582 | Yes |
| 6 | features=over-budget · width=8 | 49 | 0.630659 | Yes |
| 7 | features=price-gap · width=16 | 97 | 0.724051 | Yes |
| **8** ✓ | features=price-gap · width=32 | 193 | 0.733117 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 8 and the starter were retrained with the same three new seeds.

| Refit | Starter NDCG@10 ↑ | Selected NDCG@10 ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.58579 | 0.73927 | +0.15348 |
| 2 | 0.581115 | 0.738623 | +0.157509 |
| 3 | 0.583231 | 0.738794 | +0.155563 |
| **Mean** | 0.583379 | 0.738896 | **+0.155517** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 9 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test NDCG@10 ↑ |
|---|---|---:|---:|
| Starter | features=raw · width=32 | 161 | 0.599286 |
| Reference | features=price-gap · width=32 | 193 | 0.734037 |
| Control | Trial 8 | 193 | 0.734037 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../recsys.py) · [All trials](../../../results/search.jsonl#L25) · [Refits](../../../results/refits.jsonl#L25)

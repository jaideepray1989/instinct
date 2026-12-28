# How can a small ranker compare scores from different markets?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Neural ranking and ads · perf · `transfer.dnn.slate-scale`

## Experiment

Two upstream recommenders score each product. Their offsets and scales vary with the request, and their outputs have different predictive strength. Choose a compact slate scorer. Score the same sixteen candidates with a shared neural network.

**Objective** · Minimize model elements. Mean NDCG@10 may worsen by at most 0.02 absolute against the paired starter.

**Data** · Simulated choice data. Two noisy recommendation channels with market-dependent affine calibration.

**Held-out workload** · Larger between-market differences in the scale of each signal.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| features | `raw` | `relative`, `standardized` |
| width | `32` | `16`, `8` |

Run `python -m benchmark.autoresearch show transfer.dnn.slate-scale` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | features=raw · width=32 | 129 | 0.690472 | Yes |
| **2** ✓ | features=relative · width=8 | 33 | 0.68902 | Yes |
| 3 | features=raw · width=8 | 33 | 0.687026 | Yes |
| 4 | features=standardized · width=32 | 129 | 0.718708 | Yes |
| 5 | features=standardized · width=16 | 65 | 0.720559 | Yes |
| 6 | features=relative · width=32 | 129 | 0.695559 | Yes |
| 7 | features=relative · width=16 | 65 | 0.692895 | Yes |
| 8 | features=raw · width=16 | 65 | 0.689504 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 2 and the starter were retrained with the same three new seeds.

| Refit | Starter NDCG@10 ↑ | Selected NDCG@10 ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.651414 | 0.655937 | +0.00452317 |
| 2 | 0.652563 | 0.639451 | -0.0131119 |
| 3 | 0.651899 | 0.66065 | +0.00875176 |
| **Mean** | 0.651958 | 0.652013 | **+5.43557e-05** |

Model size changed from 129 to 33 elements (74.4% saved). The quality gate passed.

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 9 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test NDCG@10 ↑ |
|---|---|---:|---:|
| Starter | features=raw · width=32 | 129 | 0.653892 |
| Reference | features=raw · width=8 | 33 | 0.645337 |
| Control | Trial 2 | 33 | 0.646318 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../recsys.py) · [All trials](../../../results/search.jsonl#L27) · [Refits](../../../results/refits.jsonl#L27)

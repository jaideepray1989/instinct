# How should a parcel model estimate energy for larger shipments?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Set models · quality · `transfer.sets.freight`

## Experiment

Predict total handling energy from unordered packages with weight, volume and travel distance. The fourth channel marks valid packages. The batch may contain padding, which must never contribute to the estimate.

**Objective** · Minimize RMSE.

**Data** · Simulated shipments of three to eight parcels in development, with nonlinear per-parcel costs.

**Held-out workload** · Incoming shipments contain more packages than any development shipment.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| aggregation | `mean` | `sum`, `mean-count`, `additive` |
| width | `16` | `8` |

Run `python -m benchmark.autoresearch show transfer.sets.freight` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | aggregation=mean · width=16 | 353 | 1.08239 | Yes |
| 2 | aggregation=additive · width=8 | 41 | 0.403601 | Yes |
| 3 | aggregation=sum · width=16 | 353 | 0.219475 | Yes |
| 4 | aggregation=mean-count · width=8 | 121 | 0.659526 | Yes |
| 5 | aggregation=mean · width=8 | 113 | 1.16355 | Yes |
| 6 | aggregation=mean-count · width=16 | 369 | 0.528157 | Yes |
| **7** ✓ | aggregation=additive · width=16 | 81 | 0.211062 | Yes |
| 8 | aggregation=sum · width=8 | 113 | 0.468361 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 7 and the starter were retrained with the same three new seeds.

| Refit | Starter RMSE ↓ | Selected RMSE ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 3.30415 | 0.529598 | +2.77456 |
| 2 | 3.26988 | 0.365109 | +2.90477 |
| 3 | 3.31164 | 0.261379 | +3.05026 |
| **Mean** | 3.29522 | 0.385362 | **+2.90986** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 8 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test RMSE ↓ |
|---|---|---:|---:|
| Starter | aggregation=mean · width=16 | 353 | 3.4417 |
| Reference | aggregation=additive · width=16 | 81 | 0.326525 |
| Control | Trial 7 | 81 | 0.326525 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../structured.py) · [All trials](../../../results/search.jsonl#L37) · [Refits](../../../results/refits.jsonl#L37)

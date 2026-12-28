# How should a pricing model read numeric fields with sharp cutoffs?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Tabular models · quality · `search.tabular.tariff`

## Experiment

Predict a charge from ten numeric fields. Most fields change the price at fixed thresholds and one surcharge applies only when two fields are both high. Choose how to encode each field, whether to keep a separate network per field and the hidden width.

**Objective** · Minimize RMSE.

**Data** · Simulated charges with fixed thresholds, one two-field surcharge and measurement noise.

**Held-out workload** · Independent records from the same tariff.

Each fit uses 384 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| encoding | `raw` | `bins`, `periodic` |
| body | `dense` | `additive`, `crossed` |
| width | `32` | `16`, `8` |

Run `python -m benchmark.autoresearch show search.tabular.tariff` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | encoding=raw · body=dense · width=32 | 385 | 0.555573 | Yes |
| 2 | encoding=raw · body=additive · width=16 | 250 | 0.5616 | Yes |
| 3 | encoding=bins · body=dense · width=16 | 2,610 | 0.367113 | Yes |
| 4 | encoding=bins · body=additive · width=8 | 747 | 0.395467 | Yes |
| 5 | encoding=bins · body=crossed · width=16 | 2,755 | 0.375767 | Yes |
| **6** ✓ | encoding=bins · body=crossed · width=32 | 4,195 | 0.365449 | Yes |
| 7 | encoding=periodic · body=dense · width=8 | 1,377 | 0.380266 | Yes |
| 8 | encoding=bins · body=dense · width=8 | 1,314 | 0.402999 | Yes |

## Held-out result

**Improved** · 1,024 evaluation examples. Trial 6 and the starter were retrained with the same three new seeds.

| Refit | Starter RMSE ↓ | Selected RMSE ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.552006 | 0.383462 | +0.168544 |
| 2 | 0.556015 | 0.348655 | +0.20736 |
| 3 | 0.554349 | 0.403631 | +0.150718 |
| **Mean** | 0.554124 | 0.378583 | **+0.175541** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 27 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test RMSE ↓ |
|---|---|---:|---:|
| Starter | encoding=raw · body=dense · width=32 | 385 | 0.554124 |
| Reference | encoding=bins · body=crossed · width=32 | 4,195 | 0.378583 |
| Control | Trial 6 | 4,195 | 0.378583 |

The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../search.py) · [All trials](../../../results/search.jsonl#L15) · [Refits](../../../results/refits.jsonl#L15)

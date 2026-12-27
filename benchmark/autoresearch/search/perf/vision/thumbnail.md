# How can a compact decoder restore an 8×8 scan from 16 pixels?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Computer vision · perf · `search.vision.thumbnail`

## Experiment

A scanner transmits the mean intensity in each nonoverlapping 2×2 block. Choose an upsampling rule, a convolution width and whether the network predicts an image or a correction to the upsampled thumbnail. Reconstruct all 64 intensities.

**Objective** · Minimize model elements. Mean RMSE may worsen by at most 5% relative against the paired starter.

**Data** · UCI optical digits via scikit-learn load_digits, fixed stratified scan partitions. The input is a 4×4 block average.

**Held-out workload** · Public held-out scans from the same population.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| width | `16` | `12`, `8` |
| upsample | `bilinear` | `nearest` |
| path | `residual` | `direct` |

Run `python -m benchmark.autoresearch show search.vision.thumbnail` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| **1** ✓ | width=16 · upsample=bilinear · path=residual | 2,497 | 0.188773 | Yes |
| 2 | width=8 · upsample=bilinear · path=residual | 673 | 0.207925 | No |
| 3 | width=12 · upsample=bilinear · path=residual | 1,441 | 0.205668 | No |
| 4 | width=12 · upsample=bilinear · path=direct | 1,441 | 0.216201 | No |
| 5 | width=8 · upsample=nearest · path=direct | 673 | 0.210718 | No |
| 6 | width=12 · upsample=nearest · path=direct | 1,441 | 0.20579 | No |
| 7 | width=8 · upsample=bilinear · path=direct | 673 | 0.223318 | No |
| 8 | width=8 · upsample=nearest · path=residual | 673 | 0.20236 | No |

## Held-out result

**Starter retained** · 399 evaluation examples. The unchanged starter is the selected model, so each fit is reused.

| Refit | Starter RMSE ↓ | Selected RMSE ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.17957 | 0.17957 | +0 |
| 2 | 0.177402 | 0.177402 | +0 |
| 3 | 0.177674 | 0.177674 | +0 |
| **Mean** | 0.178216 | 0.178216 | **+0** |

Model size changed from 2,497 to 2,497 elements (0.0% saved). The quality gate passed.

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

[Model and data code](../../../vision.py) · [All trials](../../../results/search.jsonl#L20) · [Refits](../../../results/refits.jsonl#L20)

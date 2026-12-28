# How can a compact decoder restore an 8×8 scan from 16 pixels?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Computer vision · perf · `search.vision.thumbnail`

## Experiment

A scanner transmits the mean intensity in each nonoverlapping 2×2 block. Choose an upsampling rule, a convolution width and whether the network predicts an image or a correction to the upsampled thumbnail. Reconstruct all 64 intensities. The subpixel option convolves the thumbnail and predicts four output pixels at each position.

**Objective** · Minimize model elements. Mean RMSE may worsen by at most 5% relative against the paired starter.

**Data** · UCI optical digits via scikit-learn load_digits, fixed stratified scan partitions. The input is a 4×4 block average.

**Held-out workload** · Public held-out scans from the same population.

Each fit uses 384 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| width | `16` | `12`, `8` |
| upsample | `bilinear` | `nearest`, `subpixel` |
| path | `residual` | `direct` |

Run `python -m benchmark.autoresearch show search.vision.thumbnail` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | width=16 · upsample=bilinear · path=residual | 2,497 | 0.161974 | Yes |
| **2** ✓ | width=8 · upsample=subpixel · path=residual | 372 | 0.162705 | Yes |
| 3 | width=12 · upsample=nearest · path=residual | 1,441 | 0.164738 | Yes |
| 4 | width=8 · upsample=nearest · path=direct | 673 | 0.193336 | No |
| 5 | width=16 · upsample=subpixel · path=direct | 740 | 0.168724 | Yes |
| 6 | width=8 · upsample=subpixel · path=direct | 372 | 0.178671 | No |
| 7 | width=12 · upsample=subpixel · path=residual | 556 | 0.157352 | Yes |
| 8 | width=8 · upsample=bilinear · path=direct | 673 | 0.198094 | No |

## Held-out result

**Improved** · 399 evaluation examples. Trial 2 and the starter were retrained with the same three new seeds.

| Refit | Starter RMSE ↓ | Selected RMSE ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.164805 | 0.157989 | +0.00681607 |
| 2 | 0.160957 | 0.162932 | -0.00197485 |
| 3 | 0.157349 | 0.160525 | -0.00317644 |
| **Mean** | 0.161037 | 0.160482 | **+0.000554929** |

Model size changed from 2,497 to 372 elements (85.1% saved). The quality gate passed.

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 18 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test RMSE ↓ |
|---|---|---:|---:|
| Starter | width=16 · upsample=bilinear · path=residual | 2,497 | 0.161037 |
| Reference | width=8 · upsample=subpixel · path=residual | 372 | 0.160482 |
| Control | Trial 2 | 372 | 0.160482 |

The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../search.py) · [All trials](../../../results/search.jsonl#L20) · [Refits](../../../results/refits.jsonl#L20)

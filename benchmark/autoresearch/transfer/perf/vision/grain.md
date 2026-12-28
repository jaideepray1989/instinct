# Can a small image denoiser handle stronger sensor noise?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Computer vision · perf · `transfer.vision.grain`

## Experiment

Restore clean digit intensities from noisy grayscale scans. Choose how many local features to retain, how much spatial context to use and whether to predict the clean image or correct the observed intensities. Score all pixels without clipping predictions.

**Objective** · Minimize model elements. Mean RMSE may worsen by at most 5% relative against the paired starter.

**Data** · UCI optical digits via scikit-learn load_digits, fixed stratified scan partitions. Independent Gaussian sensor noise followed by saturation to the unit interval.

**Held-out workload** · Held-out scans have higher noise variance than any development scan.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| width | `16` | `12`, `8` |
| kernel | `3` | `1` |
| path | `direct` | `residual` |

Run `python -m benchmark.autoresearch show transfer.vision.grain` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| **1** ✓ | width=16 · kernel=3 · path=direct | 2,497 | 0.0859123 | Yes |
| 2 | width=16 · kernel=1 · path=residual | 321 | 0.0957851 | No |
| 3 | width=8 · kernel=3 · path=residual | 673 | 0.0916892 | No |
| 4 | width=16 · kernel=1 · path=direct | 321 | 0.0954418 | No |
| 5 | width=12 · kernel=1 · path=direct | 193 | 0.0932484 | No |
| 6 | width=12 · kernel=3 · path=direct | 1,441 | 0.0938765 | No |
| 7 | width=8 · kernel=3 · path=direct | 673 | 0.102728 | No |
| 8 | width=12 · kernel=1 · path=residual | 193 | 0.0981563 | No |

## Held-out result

**Starter retained** · 399 evaluation examples. The unchanged starter is the selected model, so each fit is reused.

| Refit | Starter RMSE ↓ | Selected RMSE ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.169906 | 0.169906 | +0 |
| 2 | 0.169267 | 0.169267 | +0 |
| 3 | 0.167063 | 0.167063 | +0 |
| **Mean** | 0.168745 | 0.168745 | **+0** |

Model size changed from 2,497 to 2,497 elements (0.0% saved). The quality gate passed.

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 12 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test RMSE ↓ |
|---|---|---:|---:|
| Starter | width=16 · kernel=3 · path=direct | 2,497 | 0.170387 |
| Reference | width=16 · kernel=3 · path=direct | 2,497 | 0.170387 |
| Control | Trial 1 | 2,497 | 0.170387 |

These scores come from a private pack drawn after the held-out result above. The reference has no practical gain on this test set, so no share is reported.

[Model and data code](../../../vision.py) · [All trials](../../../results/search.jsonl#L65) · [Refits](../../../results/refits.jsonl#L65)

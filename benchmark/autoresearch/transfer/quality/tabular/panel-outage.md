# How can a classifier handle an entire block of missing measurements?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Tabular models · quality · `transfer.tabular.panel-outage`

## Experiment

Predict the specimen class from thirty standardized measurements in three blocks of ten. A second input channel marks which measurements are available. Choose how to represent missing values and whether to encode blocks separately.

**Objective** · Minimize log loss.

**Data** · scikit-learn Wisconsin diagnostic breast cancer, 569 samples, stratified 60/20/20 split. Simulated missing entries, one in five on average in development.

**Held-out workload** · An entire measurement block occasionally fails alongside isolated omissions.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| missing | `zero` | `sentinel`, `flags`, `gated` |
| encoder | `joint` | `blocks` |

Run `python -m benchmark.autoresearch show transfer.tabular.panel-outage` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | missing=zero · encoder=joint | 794 | 0.073222 | Yes |
| 2 | missing=sentinel · encoder=joint | 824 | 0.0712487 | Yes |
| 3 | missing=sentinel · encoder=blocks | 620 | 0.0708327 | Yes |
| 4 | missing=zero · encoder=blocks | 590 | 0.0707442 | Yes |
| 5 | missing=gated · encoder=blocks | 1,520 | 0.0621302 | Yes |
| **6** ✓ | missing=gated · encoder=joint | 1,724 | 0.0608652 | Yes |
| 7 | missing=flags · encoder=blocks | 830 | 0.0718761 | Yes |
| 8 | missing=flags · encoder=joint | 1,514 | 0.0936028 | Yes |

## Held-out result

**Regressed** · 114 evaluation examples. Trial 6 and the starter were retrained with the same three new seeds.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.13114 | 0.139663 | -0.00852245 |
| 2 | 0.131018 | 0.135952 | -0.00493357 |
| 3 | 0.12903 | 0.124503 | +0.00452709 |
| **Mean** | 0.130396 | 0.133372 | **-0.00297631** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 8 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Log loss ↓ |
|---|---|---:|---:|
| Starter | missing=zero · encoder=joint | 794 | 0.124093 |
| Reference | missing=gated · encoder=joint | 1,724 | 0.132207 |
| Control | Trial 6 | 1,724 | 0.132207 |

These scores come from a private pack drawn after the held-out result above. The reference has no practical gain on this test set, so no share is reported.

[Model and data code](../../../structured.py) · [All trials](../../../results/search.jsonl#L55) · [Refits](../../../results/refits.jsonl#L55)

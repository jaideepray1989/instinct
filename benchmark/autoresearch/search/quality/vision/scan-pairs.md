# How should two scans be compared to verify a digit match?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Computer vision · quality · `search.vision.scan-pairs`

## Experiment

Given two distinct handwritten scans, decide whether they represent the same digit. Choose the depth of the image encoders, whether they share weights and how to compare their embeddings. The training objective uses only binary pair labels. The conv option uses two convolutional stages for each scan.

**Objective** · Maximize accuracy.

**Data** · UCI optical digits via scikit-learn load_digits, fixed stratified scan partitions. Balanced same-digit and different-digit pairs within each split.

**Held-out workload** · Public pairs from held-out scans. No training image can appear in an evaluation pair.

Each fit uses 384 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| encoder | `linear` | `mlp`, `conv` |
| weights | `shared` | `separate` |
| comparison | `absolute` | `product`, `concatenate` |

Run `python -m benchmark.autoresearch show search.vision.scan-pairs` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Accuracy ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | encoder=linear · weights=shared · comparison=absolute | 1,346 | 0.880952 | Yes |
| 2 | encoder=conv · weights=separate · comparison=product | 14,034 | 0.826441 | Yes |
| 3 | encoder=conv · weights=separate · comparison=concatenate | 14,290 | 0.587093 | Yes |
| 4 | encoder=linear · weights=separate · comparison=concatenate | 2,642 | 0.821429 | Yes |
| 5 | encoder=mlp · weights=shared · comparison=concatenate | 3,170 | 0.822682 | Yes |
| **6** ✓ | encoder=linear · weights=separate · comparison=product | 2,386 | 0.900376 | Yes |
| 7 | encoder=linear · weights=shared · comparison=concatenate | 1,602 | 0.821429 | Yes |
| 8 | encoder=mlp · weights=separate · comparison=product | 5,522 | 0.884085 | Yes |

## Held-out result

**Regressed** · 798 evaluation examples. Trial 6 and the starter were retrained with the same three new seeds.

| Refit | Starter Accuracy ↑ | Selected Accuracy ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.877193 | 0.884712 | +0.0075188 |
| 2 | 0.888471 | 0.889724 | +0.00125313 |
| 3 | 0.87218 | 0.860902 | -0.0112782 |
| **Mean** | 0.879282 | 0.878446 | **-0.000835422** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 18 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Accuracy ↑ |
|---|---|---:|---:|
| Starter | encoder=linear · weights=shared · comparison=absolute | 1,346 | 0.879282 |
| Reference | encoder=conv · weights=shared · comparison=absolute | 7,170 | 0.936508 |
| Control | Trial 6 | 2,386 | 0.878446 |

The control reached **0%** of the reference gain.

[Model and data code](../../../search.py) · [All trials](../../../results/search.jsonl#L19) · [Refits](../../../results/refits.jsonl#L19)

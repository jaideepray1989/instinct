# How should two scans be compared to verify a digit match?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Computer vision · quality · `search.vision.scan-pairs`

## Experiment

Given two distinct handwritten scans, decide whether they represent the same digit. Choose the depth of the image encoders, whether they share weights and how to compare their embeddings. The training objective uses only binary pair labels.

**Objective** · Maximize accuracy.

**Data** · UCI optical digits via scikit-learn load_digits, fixed stratified scan partitions. Balanced same-digit and different-digit pairs within each split.

**Held-out workload** · Public pairs from held-out scans. No training image can appear in an evaluation pair.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| encoder | `linear` | `mlp` |
| weights | `shared` | `separate` |
| comparison | `absolute` | `product`, `concatenate` |

Run `python -m benchmark.autoresearch show search.vision.scan-pairs` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Accuracy ↑ | Eligible |
|---:|---|---:|---:|---|
| **1** ✓ | encoder=linear · weights=shared · comparison=absolute | 1,346 | 0.85213 | Yes |
| 2 | encoder=mlp · weights=separate · comparison=concatenate | 5,778 | 0.683584 | Yes |
| 3 | encoder=mlp · weights=separate · comparison=product | 5,522 | 0.746867 | Yes |
| 4 | encoder=mlp · weights=shared · comparison=concatenate | 3,170 | 0.716792 | Yes |
| 5 | encoder=mlp · weights=separate · comparison=absolute | 5,522 | 0.641604 | Yes |
| 6 | encoder=linear · weights=separate · comparison=absolute | 2,386 | 0.786967 | Yes |
| 7 | encoder=linear · weights=separate · comparison=product | 2,386 | 0.800125 | Yes |
| 8 | encoder=linear · weights=shared · comparison=concatenate | 1,602 | 0.746867 | Yes |

## Held-out result

**Starter retained** · 798 evaluation examples. The unchanged starter is the selected model, so each fit is reused.

| Refit | Starter Accuracy ↑ | Selected Accuracy ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.860902 | 0.860902 | +0 |
| 2 | 0.857143 | 0.857143 | +0 |
| 3 | 0.863409 | 0.863409 | +0 |
| **Mean** | 0.860485 | 0.860485 | **+0** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

[Model and data code](../../../vision.py) · [All trials](../../../results/search.jsonl#L19) · [Refits](../../../results/refits.jsonl#L19)

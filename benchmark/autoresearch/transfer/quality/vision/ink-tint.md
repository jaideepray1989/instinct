# Will a digit classifier work when ink colors change?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Computer vision · quality · `transfer.vision.ink-tint`

## Experiment

In a collection of RGB scans, ink tint correlates with the digit class. The deployment palette can change while the shape remains informative. Choose how to handle color, the type of encoder and its width. Predict all ten digits.

**Objective** · Maximize accuracy.

**Data** · UCI optical digits via scikit-learn load_digits, fixed stratified scan partitions. Simulate two opposing ink tints correlated with digit parity.

**Held-out workload** · The dominant relationship between tint and digit parity reverses in the test collection.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| colors | `rgb` | `gray` |
| encoder | `mlp` | `cnn` |
| width | `16` | `8` |

Run `python -m benchmark.autoresearch show transfer.vision.ink-tint` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Accuracy ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | colors=rgb · encoder=mlp · width=16 | 3,258 | 0.944862 | Yes |
| **2** ✓ | colors=rgb · encoder=cnn · width=16 | 3,018 | 0.961153 | Yes |
| 3 | colors=gray · encoder=cnn · width=16 | 2,730 | 0.923559 | Yes |
| 4 | colors=gray · encoder=mlp · width=8 | 610 | 0.733083 | Yes |
| 5 | colors=rgb · encoder=mlp · width=8 | 1,634 | 0.907268 | Yes |
| 6 | colors=gray · encoder=mlp · width=16 | 1,210 | 0.870927 | Yes |
| 7 | colors=rgb · encoder=cnn · width=8 | 1,514 | 0.957393 | Yes |
| 8 | colors=gray · encoder=cnn · width=8 | 1,370 | 0.904762 | Yes |

## Held-out result

**Improved** · 399 evaluation examples. Trial 2 and the starter were retrained with the same three new seeds.

| Refit | Starter Accuracy ↑ | Selected Accuracy ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.581454 | 0.774436 | +0.192982 |
| 2 | 0.568922 | 0.724311 | +0.155388 |
| 3 | 0.626566 | 0.719298 | +0.0927318 |
| **Mean** | 0.592314 | 0.739348 | **+0.147034** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 8 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Accuracy ↑ |
|---|---|---:|---:|
| Starter | colors=rgb · encoder=mlp · width=16 | 3,258 | 0.565581 |
| Reference | colors=rgb · encoder=cnn · width=16 | 3,018 | 0.70259 |
| Control | Trial 2 | 3,018 | 0.70259 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../vision.py) · [All trials](../../../results/search.jsonl#L66) · [Refits](../../../results/refits.jsonl#L66)

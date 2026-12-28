# How can a batch inspector detect repeated samples without record IDs?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Set models · quality · `transfer.sets.duplicate`

## Experiment

Each unordered batch holds ten noisy six-dimensional signatures. Predict whether two records came from the same source. No labels identify individual matching pairs.

**Objective** · Maximize accuracy.

**Data** · Simulated Gaussian signatures with measurement error. Positive batches contain a repeated latent source.

**Held-out workload** · A shared batch offset changes the absolute values of every signature.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| relation | `individual` | `difference`, `squared`, `distance` |
| pool | `mean` | `max` |

Run `python -m benchmark.autoresearch show transfer.sets.duplicate` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Accuracy ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | relation=individual · pool=mean | 512 | 0.515625 | Yes |
| 2 | relation=squared · pool=max | 512 | 0.989258 | Yes |
| 3 | relation=individual · pool=max | 512 | 0.508789 | Yes |
| **4** ✓ | relation=difference · pool=max | 512 | 0.991211 | Yes |
| 5 | relation=distance · pool=mean | 452 | 0.520508 | Yes |
| 6 | relation=squared · pool=mean | 512 | 0.525391 | Yes |
| 7 | relation=difference · pool=mean | 512 | 0.524414 | Yes |
| 8 | relation=distance · pool=max | 452 | 0.991211 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 4 and the starter were retrained with the same three new seeds.

| Refit | Starter Accuracy ↑ | Selected Accuracy ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.507812 | 0.546875 | +0.0390625 |
| 2 | 0.490234 | 0.992188 | +0.501953 |
| 3 | 0.494141 | 0.980469 | +0.486328 |
| **Mean** | 0.497396 | 0.839844 | **+0.342448** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 8 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Accuracy ↑ |
|---|---|---:|---:|
| Starter | relation=individual · pool=mean | 512 | 0.465495 |
| Reference | relation=difference · pool=max | 512 | 0.671875 |
| Control | Trial 4 | 512 | 0.671875 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../structured.py) · [All trials](../../../results/search.jsonl#L36) · [Refits](../../../results/refits.jsonl#L36)

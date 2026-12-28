# Which encoder recognizes stamps inserted at new angles?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Computer vision · quality · `transfer.vision.rotated-stamps`

## Experiment

Recognize four distinct stamp designs in noisy images. Each design retains its identity under rotation. Choose an encoder, its width and a fixed set of rotated views over which to average logits. Use the same views during training and evaluation.

**Objective** · Maximize accuracy.

**Data** · Simulated binary stamp templates with randomized translation, ink density and sensor noise.

**Held-out workload** · The inspection device presents previously upright stamps at nonzero quarter turns.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| views | `1` | `2`, `4` |
| encoder | `mlp` | `cnn` |
| width | `16` | `8` |

Run `python -m benchmark.autoresearch show transfer.vision.rotated-stamps` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Accuracy ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | views=1 · encoder=mlp · width=16 | 1,108 | 0.983259 | Yes |
| 2 | views=2 · encoder=cnn · width=8 | 596 | 0.78683 | Yes |
| 3 | views=4 · encoder=cnn · width=8 | 596 | 0.526786 | Yes |
| 4 | views=4 · encoder=mlp · width=8 | 556 | 0.63058 | Yes |
| 5 | views=2 · encoder=mlp · width=8 | 556 | 0.696429 | Yes |
| **6** ✓ | views=1 · encoder=cnn · width=8 | 596 | 1 | Yes |
| 7 | views=1 · encoder=mlp · width=8 | 556 | 0.919643 | Yes |
| 8 | views=4 · encoder=mlp · width=16 | 1,108 | 0.767857 | Yes |

## Held-out result

**Regressed** · 448 evaluation examples. Trial 6 and the starter were retrained with the same three new seeds.

| Refit | Starter Accuracy ↑ | Selected Accuracy ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.183036 | 0.158482 | -0.0245536 |
| 2 | 0.145089 | 0.118304 | -0.0267857 |
| 3 | 0.158482 | 0.189732 | +0.03125 |
| **Mean** | 0.162202 | 0.155506 | **-0.00669643** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 12 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Accuracy ↑ |
|---|---|---:|---:|
| Starter | views=1 · encoder=mlp · width=16 | 1,108 | 0.167411 |
| Reference | views=1 · encoder=cnn · width=8 | 596 | 0.135417 |
| Control | Trial 6 | 596 | 0.135417 |

These scores come from a private pack drawn after the held-out result above. The reference has no practical gain on this test set, so no share is reported.

[Model and data code](../../../vision.py) · [All trials](../../../results/search.jsonl#L69) · [Refits](../../../results/refits.jsonl#L69)

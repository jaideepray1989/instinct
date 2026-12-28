# How should a CNN recognize the direction of a finer weave?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Computer vision · quality · `transfer.vision.fabric`

## Experiment

Classify the wave direction in a noisy 12×12 sinusoidal texture into four orientations. Phase, spacing and contrast vary. Choose filter size, nonlinearity and how to aggregate spatial responses before a linear classifier.

**Objective** · Minimize log loss.

**Data** · Simulated gratings with four equally likely orientations and additive Gaussian noise.

**Held-out workload** · Test gratings have shorter wavelengths than those used during development.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| kernel | `3` | `5` |
| activation | `relu` | `gelu` |
| statistics | `mean` | `energy` |

Run `python -m benchmark.autoresearch show transfer.vision.fabric` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | kernel=3 · activation=relu · statistics=mean | 172 | 1.05687 | Yes |
| 2 | kernel=3 · activation=gelu · statistics=mean | 172 | 0.949493 | Yes |
| 3 | kernel=5 · activation=relu · statistics=energy | 364 | 0.0432927 | Yes |
| 4 | kernel=5 · activation=relu · statistics=mean | 364 | 0.303802 | Yes |
| 5 | kernel=3 · activation=relu · statistics=energy | 172 | 0.382767 | Yes |
| **6** ✓ | kernel=5 · activation=gelu · statistics=energy | 364 | 0.0402972 | Yes |
| 7 | kernel=3 · activation=gelu · statistics=energy | 172 | 0.34903 | Yes |
| 8 | kernel=5 · activation=gelu · statistics=mean | 364 | 0.24483 | Yes |

## Held-out result

**Improved** · 448 evaluation examples. Trial 6 and the starter were retrained with the same three new seeds.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.915141 | 0.328884 | +0.586256 |
| 2 | 0.992692 | 0.300919 | +0.691773 |
| 3 | 1.01098 | 0.377344 | +0.633636 |
| **Mean** | 0.972937 | 0.335716 | **+0.637222** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 8 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Log loss ↓ |
|---|---|---:|---:|
| Starter | kernel=3 · activation=relu · statistics=mean | 172 | 1.03376 |
| Reference | kernel=5 · activation=gelu · statistics=energy | 364 | 0.398786 |
| Control | Trial 6 | 364 | 0.398786 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../vision.py) · [All trials](../../../results/search.jsonl#L64) · [Refits](../../../results/refits.jsonl#L64)

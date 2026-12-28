# How should a recommender trade rating quality against sample size?

[Instinct](../../../README.md) › [Plateau](../../README.md) › Neural ranking and ads · quality · `plateau.dnn.seller-trust`

## Experiment

Each shop exposes a positive-review fraction, review count in hundreds, shipping time and item quality. The fifth input is a shopper's aversion to uncertainty. Estimate which shop the shopper selects. Use no shop identities. Score all twelve candidates with one shared neural network.

**Objective** · Minimize log loss.

**Data** · Simulated observations. Binomial reviews and sampled purchases with a risk-sensitive preference for reliable evidence.

**Held-out workload** · A marketplace expansion increases the fraction of sellers with very few reviews.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| features | `raw` | `log-count`, `shrinkage` |
| width | `32` | `16`, `8` |
| interaction | `plain` | `cross`, `gate` |
| depth | `2` | `1` |
| activation | `relu` | `silu` |

## Resume a stalled search

This grid has 108 configurations. The last two trials in the optional four-trial history did not improve the incumbent. Of the 32 configurations [screened on validation](../../../PROTOCOL.md#plateau-starts), 4 untried choices beat the incumbent. These historical counts predate the [current scoring rules](../../../SCORING.md). Test whether your improvement survives retraining on new seeds.

`python -m benchmark.autoresearch start plateau.dnn.seller-trust .grove/seller-trust.json --plateau`

Trial 2 is the incumbent. Four trials remain. Use `lock --pick N` to choose the final experiment explicitly.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | features=raw · width=32 · interaction=plain · depth=2 · activation=relu | 1,280 | 1.83894 | Yes |
| 2 | features=log-count · width=32 · interaction=plain · depth=2 · activation=silu | 1,280 | 1.80592 | Yes |
| 3 | features=raw · width=8 · interaction=cross · depth=1 · activation=relu | 104 | 1.92135 | Yes |
| 4 | features=shrinkage · width=16 · interaction=gate · depth=1 · activation=silu | 240 | 1.94749 | Yes |

Run `python -m benchmark.autoresearch show plateau.dnn.seller-trust` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Equal savings favor better quality. Equal quality on quality tasks favors the smaller model.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | features=raw · width=32 · interaction=plain · depth=2 · activation=relu | 1,280 | 1.83894 | Yes |
| 2 | features=raw · width=8 · interaction=cross · depth=1 · activation=relu | 104 | 1.92135 | Yes |
| 3 | features=shrinkage · width=16 · interaction=gate · depth=1 · activation=silu | 240 | 1.94749 | Yes |
| 4 | features=raw · width=8 · interaction=cross · depth=2 · activation=silu | 176 | 1.88979 | Yes |
| **5** ✓ | features=log-count · width=32 · interaction=cross · depth=1 · activation=relu | 416 | 1.79664 | Yes |
| 6 | features=log-count · width=16 · interaction=gate · depth=1 · activation=silu | 208 | 1.9012 | Yes |
| 7 | features=shrinkage · width=32 · interaction=cross · depth=1 · activation=relu | 480 | 1.81415 | Yes |
| 8 | features=log-count · width=16 · interaction=plain · depth=1 · activation=silu | 112 | 1.89886 | Yes |

## Held-out result

**Improved** · 1,024 evaluation examples. Trial 5 and the starter were retrained with the same three new seeds.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 1.99616 | 1.89497 | +0.101189 |
| 2 | 2.00354 | 1.91505 | +0.0884979 |
| 3 | 1.97875 | 1.88956 | +0.0891808 |
| **Mean** | 1.99282 | 1.89986 | **+0.0929559** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 108 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Log loss ↓ |
|---|---|---:|---:|
| Starter | features=raw · width=32 · interaction=plain · depth=2 · activation=relu | 1,280 | 2.03487 |
| Reference | features=log-count · width=16 · interaction=cross · depth=1 · activation=relu | 208 | 1.97823 |
| Control | Trial 5 | 416 | 1.96658 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../plateau_perception.py) · [All trials](../../../results/search.jsonl#L75) · [Refits](../../../results/refits.jsonl#L75)

# What price clears an unordered supply auction?

[Instinct](../../../README.md) › [Plateau](../../README.md) › Set models · quality · `plateau.sets.clearing-price`

## Experiment

Each of twelve bids supplies a price, quantity and the auction's common target fraction of total offered quantity. Predict the marginal price when the target is filled from the cheapest end. Bid order has no meaning.

**Objective** · Minimize RMSE.

**Data** · Simulated supply curves with random market levels, positive quantities and settlement noise.

**Held-out workload** · Large bids become more common, and demand moves closer to either end of the book.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| view | `bids` | `relative`, `rank`, `soft-supply` |
| pool | `mean` | `moments`, `attention` |
| encoder | `single` | `stacked` |
| activation | `silu` | `tanh` |
| width | `24` | `16`, `8` |

## Resume a stalled search

This grid has 144 configurations. The last two trials in the optional four-trial history did not improve the incumbent. Of the 32 configurations [screened on validation](../../../PROTOCOL.md#plateau-starts), 4 untried choices beat the incumbent. These historical counts predate the [current scoring rules](../../../SCORING.md). Test whether your improvement survives retraining on new seeds.

`python -m benchmark.autoresearch start plateau.sets.clearing-price .grove/clearing-price.json --plateau`

Trial 2 is the incumbent. Four trials remain. Use `lock --pick N` to choose the final experiment explicitly.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | view=bids · pool=mean · encoder=single · activation=silu · width=24 | 721 | 0.35221 | Yes |
| 2 | view=relative · pool=moments · encoder=stacked · activation=silu · width=24 | 1,897 | 0.334045 | Yes |
| 3 | view=bids · pool=attention · encoder=stacked · activation=tanh · width=16 | 641 | 0.370286 | Yes |
| 4 | view=rank · pool=attention · encoder=stacked · activation=tanh · width=24 | 1,369 | 0.353156 | Yes |

Run `python -m benchmark.autoresearch show plateau.sets.clearing-price` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Equal savings favor better quality. Equal quality on quality tasks favors the smaller model.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | view=bids · pool=mean · encoder=single · activation=silu · width=24 | 721 | 0.35221 | Yes |
| 2 | view=bids · pool=attention · encoder=stacked · activation=tanh · width=16 | 641 | 0.370286 | Yes |
| 3 | view=rank · pool=attention · encoder=stacked · activation=tanh · width=24 | 1,369 | 0.353156 | Yes |
| 4 | view=relative · pool=mean · encoder=single · activation=tanh · width=8 | 113 | 0.367603 | Yes |
| 5 | view=relative · pool=mean · encoder=stacked · activation=silu · width=16 | 625 | 0.358994 | Yes |
| 6 | view=bids · pool=moments · encoder=single · activation=silu · width=16 | 609 | 0.344687 | Yes |
| **7** ✓ | view=soft-supply · pool=mean · encoder=stacked · activation=tanh · width=16 | 641 | 0.34014 | Yes |
| 8 | view=relative · pool=mean · encoder=single · activation=tanh · width=16 | 353 | 0.359301 | Yes |

## Held-out result

**Improved** · 768 evaluation examples. Trial 7 and the starter were retrained with the same three new seeds.

| Refit | Starter RMSE ↓ | Selected RMSE ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.561465 | 0.493766 | +0.0676984 |
| 2 | 0.517475 | 0.467561 | +0.0499139 |
| 3 | 0.5501 | 0.467392 | +0.0827072 |
| **Mean** | 0.543013 | 0.47624 | **+0.0667732** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 144 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test RMSE ↓ |
|---|---|---:|---:|
| Starter | view=bids · pool=mean · encoder=single · activation=silu · width=24 | 721 | 0.553157 |
| Reference | view=soft-supply · pool=attention · encoder=single · activation=tanh · width=24 | 769 | 0.459681 |
| Control | Trial 7 | 641 | 0.478355 |

These scores come from a private pack drawn after the held-out result above. The control reached **80%** of the reference gain.

[Model and data code](../../../plateau_structured.py) · [All trials](../../../results/search.jsonl#L82) · [Refits](../../../results/refits.jsonl#L82)

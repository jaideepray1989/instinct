# Which representation transfers across city districts?

[Instinct](../../../README.md) › [Plateau](../../README.md) › Neural ranking and ads · quality · `plateau.dnn.dispatch`

## Experiment

A pickup, destination and driver each have two map coordinates, followed by driver rating and queue delay. Dispatchers prefer nearby drivers, especially along the route. Rank the chosen driver using only this snapshot. Score all twelve candidates with one shared neural network.

**Objective** · Maximize NDCG@10.

**Data** · Simulated observations. Noisy dispatch decisions depend on distance, heading, delay and service quality.

**Held-out workload** · A new district changes the absolute coordinate range and the typical journey length.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| features | `raw` | `relative`, `geometry` |
| width | `32` | `16`, `8` |
| interaction | `plain` | `cross`, `gate` |
| depth | `2` | `1` |
| activation | `relu` | `silu` |

## Resume a stalled search

This grid has 108 configurations. The last two trials in the optional four-trial history did not improve the incumbent. Of the 32 configurations [screened on validation](../../../PROTOCOL.md#plateau-starts), 4 untried choices beat the incumbent. These historical counts predate the [current scoring rules](../../../SCORING.md). Test whether your improvement survives retraining on new seeds.

`python -m benchmark.autoresearch start plateau.dnn.dispatch .grove/dispatch.json --plateau`

Trial 2 is the incumbent. Four trials remain. Use `lock --pick N` to choose the final experiment explicitly.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | features=raw · width=32 · interaction=plain · depth=2 · activation=relu | 1,376 | 0.701607 | Yes |
| 2 | features=geometry · width=16 · interaction=cross · depth=1 · activation=silu | 208 | 0.736634 | Yes |
| 3 | features=geometry · width=16 · interaction=cross · depth=1 · activation=relu | 208 | 0.736233 | Yes |
| 4 | features=relative · width=16 · interaction=cross · depth=2 · activation=relu | 512 | 0.708409 | Yes |

Run `python -m benchmark.autoresearch show plateau.dnn.dispatch` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Equal savings favor better quality. Equal quality on quality tasks favors the smaller model.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | features=raw · width=32 · interaction=plain · depth=2 · activation=relu | 1,376 | 0.701607 | Yes |
| 2 | features=geometry · width=16 · interaction=cross · depth=1 · activation=relu | 208 | 0.736233 | Yes |
| 3 | features=geometry · width=16 · interaction=plain · depth=2 · activation=silu | 384 | 0.736776 | Yes |
| 4 | features=relative · width=16 · interaction=cross · depth=2 · activation=relu | 512 | 0.708409 | Yes |
| 5 | features=geometry · width=8 · interaction=gate · depth=1 · activation=relu | 104 | 0.736426 | Yes |
| 6 | features=raw · width=32 · interaction=cross · depth=1 · activation=relu | 608 | 0.69713 | Yes |
| **7** ✓ | features=geometry · width=32 · interaction=gate · depth=1 · activation=silu | 416 | 0.736963 | Yes |
| 8 | features=geometry · width=16 · interaction=cross · depth=2 · activation=relu | 480 | 0.734471 | Yes |

## Held-out result

**Improved** · 1,024 evaluation examples. Trial 7 and the starter were retrained with the same three new seeds.

| Refit | Starter NDCG@10 ↑ | Selected NDCG@10 ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.639987 | 0.726122 | +0.0861344 |
| 2 | 0.668894 | 0.726714 | +0.0578195 |
| 3 | 0.644713 | 0.726319 | +0.0816053 |
| **Mean** | 0.651198 | 0.726385 | **+0.0751864** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 108 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test NDCG@10 ↑ |
|---|---|---:|---:|
| Starter | features=raw · width=32 · interaction=plain · depth=2 · activation=relu | 1,376 | 0.666897 |
| Reference | features=geometry · width=8 · interaction=cross · depth=1 · activation=silu | 104 | 0.740502 |
| Control | Trial 7 | 416 | 0.742229 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../plateau_perception.py) · [All trials](../../../results/search.jsonl#L73) · [Refits](../../../results/refits.jsonl#L73)

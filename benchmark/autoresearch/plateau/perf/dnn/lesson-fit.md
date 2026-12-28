# How small can an adaptive practice recommender be?

[Instinct](../../../README.md) › [Plateau](../../README.md) › Neural ranking and ads · perf · `plateau.dnn.lesson-fit`

## Experiment

Each exercise lists three student skill estimates followed by three required skill levels, then a novelty score and a time burden. Predict which exercise a student attempts. A single weak skill can discourage a choice. Score all twelve candidates with one shared neural network.

**Objective** · Minimize model elements. Mean NDCG@10 may worsen by at most 0.02 absolute against the paired starter.

**Data** · Simulated observations. Simulated course selections with asymmetric prerequisite costs and noisy preferences.

**Held-out workload** · The next cohort has less balanced skill profiles, with a wider spread of requirements.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| features | `raw` | `gaps`, `bottleneck` |
| width | `32` | `16`, `8` |
| interaction | `plain` | `cross`, `gate` |
| depth | `2` | `1` |
| activation | `relu` | `silu` |

## Resume a stalled search

This grid has 108 configurations. The last two trials in the optional four-trial history did not improve the incumbent. Of the 32 configurations [screened on validation](../../../PROTOCOL.md#plateau-starts), 3 untried choices beat the incumbent. These historical counts predate the [current scoring rules](../../../SCORING.md). Test whether your improvement survives retraining on new seeds.

`python -m benchmark.autoresearch start plateau.dnn.lesson-fit .grove/lesson-fit.json --plateau`

Trial 2 is the incumbent. Four trials remain. Use `lock --pick N` to choose the final experiment explicitly.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | features=raw · width=32 · interaction=plain · depth=2 · activation=relu | 1,376 | 0.605125 | Yes |
| 2 | features=gaps · width=8 · interaction=cross · depth=1 · activation=relu | 152 | 0.619264 | Yes |
| 3 | features=bottleneck · width=16 · interaction=gate · depth=1 · activation=relu | 240 | 0.618942 | Yes |
| 4 | features=raw · width=32 · interaction=gate · depth=1 · activation=silu | 608 | 0.617106 | Yes |

Run `python -m benchmark.autoresearch show plateau.dnn.lesson-fit` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Equal savings favor better quality. Equal quality on quality tasks favors the smaller model.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | features=raw · width=32 · interaction=plain · depth=2 · activation=relu | 1,376 | 0.605125 | Yes |
| 2 | features=bottleneck · width=16 · interaction=gate · depth=1 · activation=relu | 240 | 0.618942 | Yes |
| 3 | features=raw · width=32 · interaction=gate · depth=1 · activation=silu | 608 | 0.617106 | Yes |
| 4 | features=gaps · width=16 · interaction=plain · depth=2 · activation=silu | 432 | 0.617812 | Yes |
| 5 | features=gaps · width=8 · interaction=plain · depth=2 · activation=relu | 152 | 0.616104 | Yes |
| 6 | features=bottleneck · width=32 · interaction=gate · depth=2 · activation=relu | 1,536 | 0.619666 | Yes |
| **7** ✓ | features=gaps · width=8 · interaction=cross · depth=1 · activation=relu | 152 | 0.619264 | Yes |
| 8 | features=bottleneck · width=32 · interaction=cross · depth=2 · activation=silu | 1,536 | 0.615791 | Yes |

## Held-out result

**Improved** · 1,024 evaluation examples. Trial 7 and the starter were retrained with the same three new seeds.

| Refit | Starter NDCG@10 ↑ | Selected NDCG@10 ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.636709 | 0.6464 | +0.00969161 |
| 2 | 0.637265 | 0.638845 | +0.00158024 |
| 3 | 0.640035 | 0.654927 | +0.0148913 |
| **Mean** | 0.638003 | 0.646724 | **+0.00872106** |

Model size changed from 1,376 to 152 elements (89.0% saved). The quality gate passed.

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 108 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test NDCG@10 ↑ |
|---|---|---:|---:|
| Starter | features=raw · width=32 · interaction=plain · depth=2 · activation=relu | 1,376 | 0.671784 |
| Reference | features=bottleneck · width=8 · interaction=plain · depth=1 · activation=silu | 64 | 0.672704 |
| Control | Trial 7 | 152 | 0.676196 |

These scores come from a private pack drawn after the held-out result above. The control reached **93%** of the reference gain.

[Model and data code](../../../plateau_perception.py) · [All trials](../../../results/search.jsonl#L74) · [Refits](../../../results/refits.jsonl#L74)

# Can a booking ranker transfer across midnight?

[Instinct](../../../README.md) › [Plateau](../../README.md) › Neural ranking and ads · quality · `plateau.dnn.appointments`

## Experiment

Each appointment lists the customer's preferred hour, offered hour (both as fractions of a day), scheduling flexibility, provider rating and fee. Scheduling errors affect customers differently. Predict which appointment the customer books. Score all twelve candidates with one shared neural network.

**Objective** · Maximize NDCG@10.

**Data** · Simulated observations. Daily time preferences with heterogeneous tolerances and noisy choices.

**Held-out workload** · Night workers replace the daytime majority. More offers straddle the date boundary.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| features | `raw` | `phase`, `wrapped` |
| width | `32` | `16`, `8` |
| interaction | `plain` | `cross`, `gate` |
| depth | `2` | `1` |
| activation | `relu` | `silu` |

## Resume a stalled search

This grid has 108 configurations. The last two trials in the optional four-trial history did not improve the incumbent. Of the 32 configurations [screened on validation](../../../PROTOCOL.md#plateau-starts), 4 untried choices beat the incumbent. These historical counts predate the [current scoring rules](../../../SCORING.md). Test whether your improvement survives retraining on new seeds.

`python -m benchmark.autoresearch start plateau.dnn.appointments .grove/appointments.json --plateau`

Trial 2 is the incumbent. Four trials remain. Use `lock --pick N` to choose the final experiment explicitly.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | features=raw · width=32 · interaction=plain · depth=2 · activation=relu | 1,280 | 0.706241 | Yes |
| 2 | features=wrapped · width=16 · interaction=gate · depth=2 · activation=relu | 480 | 0.71117 | Yes |
| 3 | features=raw · width=16 · interaction=cross · depth=2 · activation=relu | 480 | 0.689146 | Yes |
| 4 | features=phase · width=8 · interaction=cross · depth=1 · activation=relu | 136 | 0.695762 | Yes |

Run `python -m benchmark.autoresearch show plateau.dnn.appointments` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Equal savings favor better quality. Equal quality on quality tasks favors the smaller model.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | features=raw · width=32 · interaction=plain · depth=2 · activation=relu | 1,280 | 0.706241 | Yes |
| 2 | features=raw · width=16 · interaction=cross · depth=2 · activation=relu | 480 | 0.689146 | Yes |
| 3 | features=phase · width=8 · interaction=cross · depth=1 · activation=relu | 136 | 0.695762 | Yes |
| 4 | features=raw · width=8 · interaction=gate · depth=1 · activation=relu | 104 | 0.505873 | Yes |
| 5 | features=phase · width=8 · interaction=gate · depth=2 · activation=silu | 208 | 0.669036 | Yes |
| **6** ✓ | features=phase · width=32 · interaction=gate · depth=2 · activation=relu | 1,600 | 0.711447 | Yes |
| 7 | features=wrapped · width=16 · interaction=cross · depth=2 · activation=relu | 480 | 0.710719 | Yes |
| 8 | features=phase · width=8 · interaction=plain · depth=1 · activation=silu | 72 | 0.635143 | Yes |

## Held-out result

**Improved** · 1,024 evaluation examples. Trial 6 and the starter were retrained with the same three new seeds.

| Refit | Starter NDCG@10 ↑ | Selected NDCG@10 ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.610148 | 0.661782 | +0.0516343 |
| 2 | 0.598228 | 0.678245 | +0.0800168 |
| 3 | 0.597014 | 0.693202 | +0.0961877 |
| **Mean** | 0.601797 | 0.677743 | **+0.0759463** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 108 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test NDCG@10 ↑ |
|---|---|---:|---:|
| Starter | features=raw · width=32 · interaction=plain · depth=2 · activation=relu | 1,280 | 0.590834 |
| Reference | features=wrapped · width=32 · interaction=cross · depth=1 · activation=relu | 416 | 0.706112 |
| Control | Trial 6 | 1,600 | 0.696249 |

These scores come from a private pack drawn after the held-out result above. The control reached **91%** of the reference gain.

[Model and data code](../../../plateau_perception.py) · [All trials](../../../results/search.jsonl#L72) · [Refits](../../../results/refits.jsonl#L72)

# When does another impression stop producing clicks?

[Instinct](../../../README.md) › [Plateau](../../README.md) › Neural ranking and ads · quality · `plateau.dnn.ad-wearout`

## Experiment

Predict a binary ad click from prior impressions in tens, days since the last view in weeks, audience affinity, creative quality and a susceptibility score. Repetition may improve recall or cause fatigue. Keep a single neural model across the population.

**Objective** · Minimize log loss.

**Data** · Simulated observations. Bernoulli clicks from competing recall and fatigue effects with variable recovery time.

**Held-out workload** · A looser frequency cap permits substantially longer exposure histories.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| features | `raw` | `decay`, `frequency` |
| width | `32` | `16`, `8` |
| interaction | `plain` | `cross`, `gate` |
| depth | `2` | `1` |
| activation | `relu` | `silu` |

## Resume a stalled search

This grid has 108 configurations. The last two trials in the optional four-trial history did not improve the incumbent. Of the 32 configurations [screened on validation](../../../PROTOCOL.md#plateau-starts), 4 untried choices beat the incumbent. These historical counts predate the [current scoring rules](../../../SCORING.md). Test whether your improvement survives retraining on new seeds.

`python -m benchmark.autoresearch start plateau.dnn.ad-wearout .grove/ad-wearout.json --plateau`

Trial 2 is the incumbent. Four trials remain. Use `lock --pick N` to choose the final experiment explicitly.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | features=raw · width=32 · interaction=plain · depth=2 · activation=relu | 1,314 | 0.461461 | Yes |
| 2 | features=decay · width=8 · interaction=cross · depth=2 · activation=relu | 202 | 0.459485 | Yes |
| 3 | features=raw · width=16 · interaction=cross · depth=1 · activation=relu | 226 | 0.463288 | Yes |
| 4 | features=raw · width=8 · interaction=cross · depth=2 · activation=relu | 186 | 0.473534 | Yes |

Run `python -m benchmark.autoresearch show plateau.dnn.ad-wearout` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Equal savings favor better quality. Equal quality on quality tasks favors the smaller model.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | features=raw · width=32 · interaction=plain · depth=2 · activation=relu | 1,314 | 0.461461 | Yes |
| 2 | features=raw · width=16 · interaction=cross · depth=1 · activation=relu | 226 | 0.463288 | Yes |
| 3 | features=raw · width=8 · interaction=cross · depth=2 · activation=relu | 186 | 0.473534 | Yes |
| 4 | features=frequency · width=16 · interaction=cross · depth=1 · activation=relu | 258 | 0.460281 | Yes |
| 5 | features=frequency · width=32 · interaction=gate · depth=1 · activation=relu | 514 | 0.460953 | Yes |
| 6 | features=raw · width=16 · interaction=gate · depth=1 · activation=silu | 226 | 0.473205 | Yes |
| 7 | features=decay · width=16 · interaction=gate · depth=1 · activation=relu | 258 | 0.472117 | Yes |
| **8** ✓ | features=decay · width=16 · interaction=cross · depth=2 · activation=relu | 530 | 0.458309 | Yes |

## Held-out result

**Improved** · 1,024 evaluation examples. Trial 8 and the starter were retrained with the same three new seeds.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.352638 | 0.355361 | -0.00272253 |
| 2 | 0.372223 | 0.354087 | +0.0181357 |
| 3 | 0.363488 | 0.36355 | -6.18994e-05 |
| **Mean** | 0.362783 | 0.357666 | **+0.0051171** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 108 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Log loss ↓ |
|---|---|---:|---:|
| Starter | features=raw · width=32 · interaction=plain · depth=2 · activation=relu | 1,314 | 0.372131 |
| Reference | features=frequency · width=32 · interaction=cross · depth=2 · activation=silu | 1,570 | 0.34789 |
| Control | Trial 8 | 530 | 0.399552 |

These scores come from a private pack drawn after the held-out result above. The control reached **0%** of the reference gain.

[Model and data code](../../../plateau_perception.py) · [All trials](../../../results/search.jsonl#L71) · [Refits](../../../results/refits.jsonl#L71)

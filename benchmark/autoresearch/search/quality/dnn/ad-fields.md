# How should a conversion model combine dense fields at different scales?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Neural ranking and ads · quality · `search.dnn.ad-fields`

## Experiment

A single ad model predicts conversion after a click. Five numeric fields span several orders of magnitude alongside two continuous engagement features and a one-hot campaign. Compare input transforms without using batch statistics at serving time.

**Objective** · Minimize log loss.

**Data** · Simulated clicks with heavy-tailed fields, campaign effects and Bernoulli conversion labels.

**Held-out workload** · New clicks from the same campaign mix.

Each fit uses 384 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| features | `raw` | `log`, `bounded` |
| width | `32` | `16`, `8` |

[Example architecture](../../../configs/examples/search.dnn.ad-fields.json) · [How to submit a JSON configuration](../../../configs/README.md#propose-a-model)

Run `python -m benchmark.autoresearch show search.dnn.ad-fields` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | features=raw · width=32 | 450 | 0.636412 | Yes |
| **2** ✓ | features=log · width=8 | 114 | 0.453013 | Yes |
| 3 | features=raw · width=16 | 226 | 0.61018 | Yes |
| 4 | features=raw · width=8 | 114 | 0.560191 | Yes |
| 5 | features=bounded · width=16 | 226 | 0.472216 | Yes |
| 6 | features=bounded · width=8 | 114 | 0.47321 | Yes |
| 7 | features=log · width=16 | 226 | 0.456592 | Yes |
| 8 | features=log · width=32 | 450 | 0.457771 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 2 and the starter were retrained with the same three new seeds.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.546021 | 0.425144 | +0.120877 |
| 2 | 0.493665 | 0.43415 | +0.0595151 |
| 3 | 0.556842 | 0.420042 | +0.1368 |
| **Mean** | 0.532176 | 0.426445 | **+0.105731** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 9 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Log loss ↓ |
|---|---|---:|---:|
| Starter | features=raw · width=32 | 450 | 0.532176 |
| Reference | features=log · width=8 | 114 | 0.426445 |
| Control | Trial 2 | 114 | 0.426445 |

The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../search.py) · [All trials](../../../results/search.jsonl#L1) · [Refits](../../../results/refits.jsonl#L1)

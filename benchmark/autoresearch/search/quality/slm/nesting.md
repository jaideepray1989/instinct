# What memory tracks the innermost open bracket?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Small language models · quality · `search.slm.nesting`

## Experiment

A stream of sixteen symbols opens and closes three types of bracket among filler symbols. Every closing bracket matches the most recent open one. Predict which type is still open at the innermost level. The most recently opened bracket is often closed already.

**Objective** · Minimize log loss.

**Data** · Simulated bracket streams that finish with at least one bracket open.

**Held-out workload** · Independent streams from the same grammar.

Each fit uses 384 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| mixer | `conv` | `gru`, `attention` |
| readout | `mean` | `gated`, `last` |
| width | `24` | `16`, `12` |

Run `python -m benchmark.autoresearch show search.slm.nesting` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | mixer=conv · readout=mean · width=24 | 4,395 | 0.464983 | Yes |
| **2** ✓ | mixer=gru · readout=gated · width=24 | 4,516 | 0.201057 | Yes |
| 3 | mixer=conv · readout=gated · width=12 | 1,348 | 0.383212 | Yes |
| 4 | mixer=conv · readout=mean · width=12 | 1,335 | 0.478996 | Yes |
| 5 | mixer=gru · readout=mean · width=12 | 1,383 | 0.479905 | Yes |
| 6 | mixer=conv · readout=mean · width=16 | 2,163 | 0.431532 | Yes |
| 7 | mixer=attention · readout=gated · width=24 | 3,316 | 0.437741 | Yes |
| 8 | mixer=conv · readout=last · width=12 | 1,335 | 0.771503 | Yes |

## Held-out result

**Improved** · 1,024 evaluation examples. Trial 2 and the starter were retrained with the same three new seeds.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.418606 | 0.20117 | +0.217435 |
| 2 | 0.46291 | 0.198492 | +0.264417 |
| 3 | 0.472466 | 0.259198 | +0.213268 |
| **Mean** | 0.451327 | 0.21962 | **+0.231707** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 27 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Log loss ↓ |
|---|---|---:|---:|
| Starter | mixer=conv · readout=mean · width=24 | 4,395 | 0.451327 |
| Reference | mixer=gru · readout=last · width=24 | 4,491 | 0.182083 |
| Control | Trial 2 | 4,516 | 0.21962 |

The control reached **86%** of the reference gain.

[Model and data code](../../../search.py) · [All trials](../../../results/search.jsonl#L12) · [Refits](../../../results/refits.jsonl#L12)

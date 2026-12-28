# Can a small decoder switch rules based on an instruction?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Small language models · quality · `transfer.slm.routing`

## Experiment

An instruction in the first slot chooses which of three registers at the end of the prompt to read. Other tokens are distractors. Compare a shared head and input-conditioned experts.

**Objective** · Maximize accuracy.

**Data** · Simulated 16-token contexts with a known prediction rule.

**Held-out workload** · The least common instruction during training becomes the most common.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| mixer | `gru` | `conv`, `attention`, `ffn` |
| width | `24` | `16`, `12` |
| readout | `last` | `mean`, `gated` |
| experts | `shared` | `mixture` |

Run `python -m benchmark.autoresearch show transfer.slm.routing` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Accuracy ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | mixer=gru · width=24 · readout=last · experts=shared | 4,516 | 0.59375 | Yes |
| 2 | mixer=conv · width=16 · readout=last · experts=mixture | 2,367 | 0.596354 | Yes |
| 3 | mixer=ffn · width=24 · readout=mean · experts=shared | 3,292 | 0.582682 | Yes |
| 4 | mixer=ffn · width=24 · readout=mean · experts=mixture | 3,567 | 0.56901 | Yes |
| 5 | mixer=gru · width=24 · readout=gated · experts=mixture | 4,816 | 0.570964 | Yes |
| 6 | mixer=conv · width=16 · readout=mean · experts=shared | 2,180 | 0.601562 | Yes |
| **7** ✓ | mixer=attention · width=12 · readout=gated · experts=shared | 1,097 | 0.722005 | Yes |
| 8 | mixer=conv · width=12 · readout=gated · experts=shared | 1,361 | 0.598958 | Yes |

## Held-out result

**Improved** · 768 evaluation examples. Trial 7 and the starter were retrained with the same three new seeds.

| Refit | Starter Accuracy ↑ | Selected Accuracy ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.46224 | 0.407552 | -0.0546875 |
| 2 | 0.457031 | 0.609375 | +0.152344 |
| 3 | 0.492188 | 0.496094 | +0.00390625 |
| **Mean** | 0.470486 | 0.50434 | **+0.0338542** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 72 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Accuracy ↑ |
|---|---|---:|---:|
| Starter | mixer=gru · width=24 · readout=last · experts=shared | 4,516 | 0.476562 |
| Reference | mixer=attention · width=24 · readout=gated · experts=shared | 3,341 | 0.671007 |
| Control | Trial 7 | 1,097 | 0.559462 |

These scores come from a private pack drawn after the held-out result above. The control reached **43%** of the reference gain.

[Model and data code](../../../language.py) · [All trials](../../../results/search.jsonl#L50) · [Refits](../../../results/refits.jsonl#L50)

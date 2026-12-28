# Can a decoder follow a relative pointer?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Small language models · quality · `transfer.slm.relative`

## Experiment

The last token points to one of the preceding four positions. Return the referenced value. Use the same vocabulary and context budget for every offset.

**Objective** · Maximize accuracy.

**Data** · Simulated 16-token contexts with a known prediction rule.

**Held-out workload** · The offset distribution shifts toward longer distances.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| mixer | `gru` | `conv`, `attention`, `ffn` |
| width | `24` | `16`, `12` |
| readout | `last` | `mean`, `gated` |
| position | `learned` | `none` |

Run `python -m benchmark.autoresearch show transfer.slm.relative` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Accuracy ↑ | Eligible |
|---:|---|---:|---:|---|
| **1** ✓ | mixer=gru · width=24 · readout=last · position=learned | 4,616 | 0.727214 | Yes |
| 2 | mixer=ffn · width=24 · readout=last · position=none | 3,008 | 0.141276 | Yes |
| 3 | mixer=ffn · width=24 · readout=gated · position=none | 3,033 | 0.254557 | Yes |
| 4 | mixer=gru · width=16 · readout=mean · position=none | 2,056 | 0.283854 | Yes |
| 5 | mixer=gru · width=16 · readout=gated · position=none | 2,073 | 0.530599 | Yes |
| 6 | mixer=gru · width=24 · readout=gated · position=learned | 4,641 | 0.701823 | Yes |
| 7 | mixer=attention · width=16 · readout=mean · position=none | 1,512 | 0.248047 | Yes |
| 8 | mixer=ffn · width=12 · readout=last · position=none | 932 | 0.134766 | Yes |

## Held-out result

**Starter retained** · 768 evaluation examples. The unchanged starter is the selected model, so each fit is reused.

| Refit | Starter Accuracy ↑ | Selected Accuracy ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.472656 | 0.472656 | +0 |
| 2 | 0.433594 | 0.433594 | +0 |
| 3 | 0.432292 | 0.432292 | +0 |
| **Mean** | 0.446181 | 0.446181 | **+0** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 72 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Accuracy ↑ |
|---|---|---:|---:|
| Starter | mixer=gru · width=24 · readout=last · position=learned | 4,616 | 0.37934 |
| Reference | mixer=conv · width=24 · readout=gated · position=learned | 4,545 | 1 |
| Control | Trial 1 | 4,616 | 0.37934 |

These scores come from a private pack drawn after the held-out result above. The control reached **0%** of the reference gain.

[Model and data code](../../../language.py) · [All trials](../../../results/search.jsonl#L48) · [Refits](../../../results/refits.jsonl#L48)

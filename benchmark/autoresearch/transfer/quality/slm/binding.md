# Can a decoder look up a value by its key?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Small language models · quality · `transfer.slm.binding`

## Experiment

A stream contains distinct keys, each followed by one random value. The last token repeats a key. Predict its associated value with no external lookup table.

**Objective** · Maximize accuracy.

**Data** · Simulated 16-token contexts with a known prediction rule.

**Held-out workload** · More distinct key-value pairs precede the query.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| mixer | `gru` | `attention`, `shifted-key` |
| width | `24` | `16`, `12` |
| readout | `last` | `mean`, `gated` |
| position | `learned` | `none` |

Run `python -m benchmark.autoresearch show transfer.slm.binding` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Accuracy ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | mixer=gru · width=24 · readout=last · position=learned | 4,616 | 0.30013 | Yes |
| 2 | mixer=attention · width=16 · readout=mean · position=learned | 1,768 | 0.276693 | Yes |
| 3 | mixer=gru · width=12 · readout=gated · position=learned | 1,461 | 0.309896 | Yes |
| **4** ✓ | mixer=shifted-key · width=24 · readout=last · position=none | 1,232 | 1 | Yes |
| 5 | mixer=gru · width=16 · readout=last · position=learned | 2,312 | 0.203125 | Yes |
| 6 | mixer=shifted-key · width=24 · readout=mean · position=none | 1,232 | 0.56901 | Yes |
| 7 | mixer=gru · width=16 · readout=last · position=none | 2,056 | 0.183594 | Yes |
| 8 | mixer=shifted-key · width=12 · readout=gated · position=none | 489 | 0.565104 | Yes |

## Held-out result

**Improved** · 768 evaluation examples. Trial 4 and the starter were retrained with the same three new seeds.

| Refit | Starter Accuracy ↑ | Selected Accuracy ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.28776 | 1 | +0.71224 |
| 2 | 0.278646 | 1 | +0.721354 |
| 3 | 0.268229 | 1 | +0.731771 |
| **Mean** | 0.278212 | 1 | **+0.721788** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 54 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Accuracy ↑ |
|---|---|---:|---:|
| Starter | mixer=gru · width=24 · readout=last · position=learned | 4,616 | 0.292101 |
| Reference | mixer=shifted-key · width=24 · readout=last · position=learned | 1,616 | 1 |
| Control | Trial 4 | 1,232 | 1 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../language.py) · [All trials](../../../results/search.jsonl#L39) · [Refits](../../../results/refits.jsonl#L39)

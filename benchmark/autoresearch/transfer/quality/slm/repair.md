# Can a decoder restore a missing token in a repeated phrase?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Small language models · quality · `transfer.slm.repair`

## Experiment

Two copies of the same short random phrase appear in a longer stream. One token in the second copy is masked. Recover its identity using the intact copy.

**Objective** · Maximize accuracy.

**Data** · Simulated 16-token contexts with a known prediction rule.

**Held-out workload** · A longer gap separates the two copies.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| mixer | `gru` | `conv`, `attention`, `ffn` |
| width | `24` | `16`, `12` |
| readout | `last` | `mean`, `gated` |
| position | `learned` | `none` |

Run `python -m benchmark.autoresearch show transfer.slm.repair` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Accuracy ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | mixer=gru · width=24 · readout=last · position=learned | 4,616 | 0.174479 | Yes |
| 2 | mixer=conv · width=16 · readout=mean · position=learned | 2,248 | 0.338542 | Yes |
| 3 | mixer=conv · width=24 · readout=mean · position=none | 4,136 | 0.28125 | Yes |
| 4 | mixer=gru · width=24 · readout=gated · position=none | 4,257 | 0.306641 | Yes |
| 5 | mixer=gru · width=24 · readout=mean · position=learned | 4,616 | 0.307943 | Yes |
| 6 | mixer=gru · width=24 · readout=gated · position=learned | 4,641 | 0.39388 | Yes |
| **7** ✓ | mixer=conv · width=24 · readout=gated · position=learned | 4,545 | 0.464193 | Yes |
| 8 | mixer=conv · width=16 · readout=last · position=none | 1,992 | 0.127604 | Yes |

## Held-out result

**Regressed** · 768 evaluation examples. Trial 7 and the starter were retrained with the same three new seeds.

| Refit | Starter Accuracy ↑ | Selected Accuracy ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.15625 | 0.170573 | +0.0143229 |
| 2 | 0.183594 | 0.171875 | -0.0117188 |
| 3 | 0.152344 | 0.145833 | -0.00651042 |
| **Mean** | 0.164062 | 0.16276 | **-0.00130208** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 72 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Accuracy ↑ |
|---|---|---:|---:|
| Starter | mixer=gru · width=24 · readout=last · position=learned | 4,616 | 0.138021 |
| Reference | mixer=conv · width=24 · readout=gated · position=learned | 4,545 | 0.141059 |
| Control | Trial 7 | 4,545 | 0.141059 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../language.py) · [All trials](../../../results/search.jsonl#L49) · [Refits](../../../results/refits.jsonl#L49)

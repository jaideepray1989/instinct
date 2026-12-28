# Does a compact model retain both endpoints?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Small language models · quality · `transfer.slm.first-last`

## Experiment

Determine whether the first and last tokens match. The classes are balanced and interior tokens are distractors. Neither endpoint alone predicts the label.

**Objective** · Maximize accuracy.

**Data** · Simulated 16-token contexts with a known prediction rule.

**Held-out workload** · Interior tokens repeat the first endpoint more often.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| mixer | `gru` | `conv`, `attention`, `ffn` |
| width | `24` | `16`, `12` |
| readout | `last` | `mean`, `gated`, `product` |
| position | `learned` | `none` |

Run `python -m benchmark.autoresearch show transfer.slm.first-last` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Accuracy ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | mixer=gru · width=24 · readout=last · position=learned | 4,466 | 0.51237 | Yes |
| 2 | mixer=ffn · width=12 · readout=mean · position=learned | 1,046 | 0.49349 | Yes |
| 3 | mixer=conv · width=24 · readout=gated · position=learned | 4,395 | 0.511068 | Yes |
| 4 | mixer=conv · width=16 · readout=gated · position=learned | 2,163 | 0.498698 | Yes |
| **5** ✓ | mixer=attention · width=16 · readout=last · position=learned | 1,666 | 0.83724 | Yes |
| 6 | mixer=ffn · width=16 · readout=last · position=learned | 1,650 | 0.513021 | Yes |
| 7 | mixer=ffn · width=24 · readout=last · position=learned | 3,242 | 0.519531 | Yes |
| 8 | mixer=attention · width=12 · readout=gated · position=learned | 1,071 | 0.501302 | Yes |

## Held-out result

**Improved** · 768 evaluation examples. Trial 5 and the starter were retrained with the same three new seeds.

| Refit | Starter Accuracy ↑ | Selected Accuracy ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.485677 | 0.734375 | +0.248698 |
| 2 | 0.497396 | 0.99349 | +0.496094 |
| 3 | 0.484375 | 0.723958 | +0.239583 |
| **Mean** | 0.489149 | 0.817274 | **+0.328125** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 96 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Accuracy ↑ |
|---|---|---:|---:|
| Starter | mixer=gru · width=24 · readout=last · position=learned | 4,466 | 0.499566 |
| Reference | mixer=gru · width=24 · readout=product · position=learned | 4,466 | 1 |
| Control | Trial 5 | 1,666 | 0.574653 |

These scores come from a private pack drawn after the held-out result above. The control reached **15%** of the reference gain.

[Model and data code](../../../language.py) · [All trials](../../../results/search.jsonl#L43) · [Refits](../../../results/refits.jsonl#L43)

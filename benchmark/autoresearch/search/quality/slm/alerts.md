# How can a monitor tell which service is still failing?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Small language models · quality · `search.slm.alerts`

## Experiment

Six services raise and resolve alerts in a stream of sixteen events, with unrelated events in between. Exactly one service has an alert that nobody resolved. Predict that service. One label in ten names a different service at random.

**Objective** · Minimize log loss.

**Data** · Simulated alert streams with ten percent label noise.

**Held-out workload** · Independent streams with the same event mix and label noise.

Each fit uses 384 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| mixer | `conv` | `gru`, `attention` |
| readout | `mean` | `gated`, `last` |
| width | `24` | `12` |
| position | `learned` | `none` |

Run `python -m benchmark.autoresearch show search.slm.alerts` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | mixer=conv · readout=mean · width=24 · position=learned | 4,470 | 0.790473 | Yes |
| 2 | mixer=conv · readout=last · width=24 · position=none | 4,086 | 1.19874 | Yes |
| **3** ✓ | mixer=gru · readout=last · width=12 · position=learned | 1,422 | 0.533205 | Yes |
| 4 | mixer=attention · readout=last · width=24 · position=none | 2,982 | 0.970318 | Yes |
| 5 | mixer=gru · readout=mean · width=24 · position=none | 4,182 | 0.98523 | Yes |
| 6 | mixer=gru · readout=mean · width=24 · position=learned | 4,566 | 0.910109 | Yes |
| 7 | mixer=attention · readout=mean · width=12 · position=learned | 1,110 | 0.689502 | Yes |
| 8 | mixer=attention · readout=last · width=12 · position=learned | 1,110 | 0.747776 | Yes |

## Held-out result

**Improved** · 1,024 evaluation examples. Trial 3 and the starter were retrained with the same three new seeds.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.822538 | 0.547591 | +0.274947 |
| 2 | 0.80825 | 0.547081 | +0.26117 |
| 3 | 0.875691 | 0.528977 | +0.346714 |
| **Mean** | 0.835493 | 0.541216 | **+0.294277** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 36 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Log loss ↓ |
|---|---|---:|---:|
| Starter | mixer=conv · readout=mean · width=24 · position=learned | 4,470 | 0.835493 |
| Reference | mixer=gru · readout=last · width=24 · position=none | 4,182 | 0.51425 |
| Control | Trial 3 | 1,422 | 0.541216 |

The control reached **92%** of the reference gain.

[Model and data code](../../../search.py) · [All trials](../../../results/search.jsonl#L8) · [Refits](../../../results/refits.jsonl#L8)

# Can a prefix model continue an earlier subsequence?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Small language models · quality · `transfer.slm.induction`

## Experiment

The final two symbols reproduce a unique adjacent pair from earlier in the stream. Predict the symbol that followed the pair. Each part alone occurs in two earlier pairs.

**Objective** · Maximize accuracy.

**Data** · Simulated 16-token contexts with a known prediction rule.

**Held-out workload** · The copied pair comes from further back.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| mixer | `gru` | `attention`, `shifted-key` |
| width | `24` | `16`, `12` |
| readout | `last` | `mean`, `gated` |
| position | `learned` | `none` |

Run `python -m benchmark.autoresearch show transfer.slm.induction` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Accuracy ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | mixer=gru · width=24 · readout=last · position=learned | 4,616 | 0.313151 | Yes |
| 2 | mixer=attention · width=16 · readout=gated · position=learned | 1,785 | 0.327474 | Yes |
| 3 | mixer=attention · width=16 · readout=mean · position=learned | 1,768 | 0.308594 | Yes |
| **4** ✓ | mixer=shifted-key · width=12 · readout=mean · position=none | 476 | 0.624349 | Yes |
| 5 | mixer=gru · width=16 · readout=gated · position=none | 2,073 | 0.259766 | Yes |
| 6 | mixer=gru · width=12 · readout=gated · position=learned | 1,461 | 0.315104 | Yes |
| 7 | mixer=gru · width=12 · readout=last · position=none | 1,256 | 0.188151 | Yes |
| 8 | mixer=attention · width=24 · readout=gated · position=learned | 3,441 | 0.329427 | Yes |

## Held-out result

**Improved** · 768 evaluation examples. Trial 4 and the starter were retrained with the same three new seeds.

| Refit | Starter Accuracy ↑ | Selected Accuracy ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.210938 | 0.589844 | +0.378906 |
| 2 | 0.0963542 | 0.619792 | +0.523438 |
| 3 | 0.106771 | 0.583333 | +0.476563 |
| **Mean** | 0.138021 | 0.597656 | **+0.459635** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 54 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Accuracy ↑ |
|---|---|---:|---:|
| Starter | mixer=gru · width=24 · readout=last · position=learned | 4,616 | 0.110243 |
| Reference | mixer=shifted-key · width=24 · readout=last · position=learned | 1,616 | 1 |
| Control | Trial 4 | 476 | 0.663194 |

These scores come from a private pack drawn after the held-out result above. The control reached **62%** of the reference gain.

[Model and data code](../../../language.py) · [All trials](../../../results/search.jsonl#L45) · [Refits](../../../results/refits.jsonl#L45)

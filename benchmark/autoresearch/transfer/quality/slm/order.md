# Can a model recover event order without a fixed timestamp?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Small language models · quality · `transfer.slm.order`

## Experiment

Two distinct markers each occur exactly once. Predict which came first. Each marker has the same marginal frequency and the background vocabulary is shared.

**Objective** · Minimize log loss.

**Data** · Simulated 16-token contexts with a known prediction rule.

**Held-out workload** · The two events are much closer together.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| mixer | `conv` | `gru`, `attention` |
| width | `24` | `16`, `12` |
| readout | `mean` | `gated`, `last` |
| position | `learned` | `none` |

Run `python -m benchmark.autoresearch show transfer.slm.order` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | mixer=conv · width=24 · readout=mean · position=learned | 4,370 | 0.00610487 | Yes |
| 2 | mixer=attention · width=12 · readout=last · position=learned | 1,058 | 0.426716 | Yes |
| 3 | mixer=gru · width=24 · readout=gated · position=learned | 4,491 | 0.00096662 | Yes |
| **4** ✓ | mixer=gru · width=24 · readout=mean · position=none | 4,082 | 0.000833229 | Yes |
| 5 | mixer=gru · width=12 · readout=mean · position=none | 1,178 | 0.329635 | Yes |
| 6 | mixer=attention · width=24 · readout=last · position=learned | 3,266 | 0.328696 | Yes |
| 7 | mixer=conv · width=12 · readout=mean · position=none | 1,130 | 0.50833 | Yes |
| 8 | mixer=conv · width=16 · readout=gated · position=learned | 2,163 | 0.00171505 | Yes |

## Held-out result

**Improved** · 768 evaluation examples. Trial 4 and the starter were retrained with the same three new seeds.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 1.10228 | 0.0685667 | +1.03371 |
| 2 | 1.72656 | 0.024765 | +1.7018 |
| 3 | 1.02292 | 0.00702307 | +1.0159 |
| **Mean** | 1.28392 | 0.0334516 | **+1.25047** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 54 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Log loss ↓ |
|---|---|---:|---:|
| Starter | mixer=conv · width=24 · readout=mean · position=learned | 4,370 | 1.14288 |
| Reference | mixer=gru · width=24 · readout=gated · position=none | 4,107 | 0.0505353 |
| Control | Trial 4 | 4,082 | 0.0444377 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../language.py) · [All trials](../../../results/search.jsonl#L46) · [Refits](../../../results/refits.jsonl#L46)

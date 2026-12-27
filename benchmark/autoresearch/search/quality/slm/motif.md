# Can a short motif be detected anywhere in a stream?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Small language models · quality · `search.slm.motif`

## Experiment

Decide whether the adjacent symbols 8 then 9 occur together. Both markers are always present. Control for marginal token frequency by changing only their spacing.

**Objective** · Minimize log loss.

**Data** · Simulated 16-token contexts with a known prediction rule.

**Held-out workload** · Independent streams and motif positions.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| mixer | `conv` | `gru`, `attention` |
| width | `24` | `16`, `12` |
| readout | `mean` | `gated`, `last` |

Run `python -m benchmark.autoresearch show search.slm.motif` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | mixer=conv · width=24 · readout=mean | 4,370 | 0.00148275 | Yes |
| 2 | mixer=attention · width=16 · readout=mean | 1,666 | 0.691854 | Yes |
| 3 | mixer=gru · width=12 · readout=mean | 1,370 | 0.00226794 | Yes |
| 4 | mixer=gru · width=12 · readout=last | 1,370 | 0.00738453 | Yes |
| **5** ✓ | mixer=conv · width=24 · readout=gated | 4,395 | 0.000461956 | Yes |
| 6 | mixer=attention · width=24 · readout=last | 3,266 | 0.694836 | Yes |
| 7 | mixer=gru · width=16 · readout=mean | 2,210 | 0.00125902 | Yes |
| 8 | mixer=conv · width=24 · readout=last | 4,370 | 0.577468 | Yes |

## Held-out result

**Regressed** · 768 evaluation examples. Trial 5 and the starter were retrained with the same three new seeds.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.000442145 | 0.00047544 | -3.32953e-05 |
| 2 | 0.000510083 | 0.000589728 | -7.96442e-05 |
| 3 | 0.000405529 | 0.000603839 | -0.00019831 |
| **Mean** | 0.000452586 | 0.000556335 | **-0.00010375** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

[Model and data code](../../../language.py) · [All trials](../../../results/search.jsonl#L12) · [Refits](../../../results/refits.jsonl#L12)

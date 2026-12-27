# How can a decoder copy the value following a marker?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Small language models · quality · `search.slm.marked`

## Experiment

A single marker appears at a varying position among distractors. Recover the symbol immediately after it. The final symbol never carries the answer by construction.

**Objective** · Minimize log loss.

**Data** · Simulated 16-token contexts with a known prediction rule.

**Held-out workload** · Fresh markers and independent distractors.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| mixer | `conv` | `gru`, `attention` |
| width | `24` | `16`, `12` |
| readout | `mean` | `gated`, `last` |

Run `python -m benchmark.autoresearch show search.slm.marked` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| **1** ✓ | mixer=conv · width=24 · readout=mean | 4,520 | 0.00699198 | Yes |
| 2 | mixer=attention · width=24 · readout=last | 3,416 | 2.00813 | Yes |
| 3 | mixer=gru · width=12 · readout=last | 1,448 | 1.82114 | Yes |
| 4 | mixer=attention · width=16 · readout=mean | 1,768 | 1.93315 | Yes |
| 5 | mixer=gru · width=12 · readout=gated | 1,461 | 0.0819982 | Yes |
| 6 | mixer=gru · width=16 · readout=mean | 2,312 | 0.0630381 | Yes |
| 7 | mixer=attention · width=16 · readout=last | 1,768 | 2.01714 | Yes |
| 8 | mixer=gru · width=12 · readout=mean | 1,448 | 0.75073 | Yes |

## Held-out result

**Starter retained** · 768 evaluation examples. The unchanged starter is the selected model, so each fit is reused.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.00770377 | 0.00770377 | +0 |
| 2 | 0.00514607 | 0.00514607 | +0 |
| 3 | 0.00641033 | 0.00641033 | +0 |
| **Mean** | 0.00642006 | 0.00642006 | **+0** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

[Model and data code](../../../language.py) · [All trials](../../../results/search.jsonl#L11) · [Refits](../../../results/refits.jsonl#L11)

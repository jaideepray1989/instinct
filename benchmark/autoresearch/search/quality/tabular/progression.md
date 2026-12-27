# What kind of nonlinear correction helps predict progression in a small cohort?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Tabular models · quality · `search.tabular.progression`

## Experiment

Predict a standardized one-year progression score from ten baseline measurements. Compare a dense hidden layer with per-feature nonlinearities and an optional direct linear path. No additional patient measurements are available.

**Objective** · Minimize RMSE.

**Data** · scikit-learn Diabetes, 442 patients, random 60/20/20 split. Train-only target z scores.

**Held-out workload** · Public test partition from the same collection.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| body | `dense` | `additive` |
| activation | `relu` | `tanh`, `silu` |
| shortcut | `none` | `linear` |

Run `python -m benchmark.autoresearch show search.tabular.progression` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| **1** ✓ | body=dense · activation=relu · shortcut=none | 481 | 0.774746 | Yes |
| 2 | body=dense · activation=silu · shortcut=none | 481 | 0.788632 | Yes |
| 3 | body=dense · activation=silu · shortcut=linear | 491 | 0.785443 | Yes |
| 4 | body=additive · activation=relu · shortcut=none | 121 | 0.803749 | Yes |
| 5 | body=dense · activation=tanh · shortcut=linear | 491 | 0.817663 | Yes |
| 6 | body=additive · activation=relu · shortcut=linear | 131 | 0.800134 | Yes |
| 7 | body=dense · activation=tanh · shortcut=none | 481 | 0.819544 | Yes |
| 8 | body=additive · activation=tanh · shortcut=none | 121 | 0.817481 | Yes |

## Held-out result

**Starter retained** · 89 evaluation examples. The unchanged starter is the selected model, so each fit is reused.

| Refit | Starter RMSE ↓ | Selected RMSE ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.71471 | 0.71471 | +0 |
| 2 | 0.7042 | 0.7042 | +0 |
| 3 | 0.702274 | 0.702274 | +0 |
| **Mean** | 0.707061 | 0.707061 | **+0** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

[Model and data code](../../../structured.py) · [All trials](../../../results/search.jsonl#L15) · [Refits](../../../results/refits.jsonl#L15)

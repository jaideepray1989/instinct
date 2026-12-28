# How much of a strength predictor should different materials share?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Tabular models · perf · `transfer.tabular.material-grades`

## Experiment

Estimate strength from eight process readings and one of three known material grades. The grades have different response curves and one is relatively rare. Choose where to specialize the predictor and how many hidden units to retain.

**Objective** · Minimize model elements. Mean RMSE may worsen by at most 5% relative against the paired starter.

**Data** · Simulated process measurements with shared and grade-dependent coefficients and measurement noise.

**Held-out workload** · Production shifts toward the grade least common in the training records.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| sharing | `concatenate` | `heads`, `separate`, `soft-routing` |
| width | `24` | `10` |

Run `python -m benchmark.autoresearch show transfer.tabular.material-grades` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | sharing=concatenate · width=24 | 313 | 0.74493 | Yes |
| 2 | sharing=separate · width=10 | 303 | 0.396823 | Yes |
| 3 | sharing=concatenate · width=10 | 131 | 0.836651 | No |
| 4 | sharing=soft-routing · width=10 | 315 | 0.652092 | Yes |
| **5** ✓ | sharing=heads · width=10 | 123 | 0.567952 | Yes |
| 6 | sharing=soft-routing · width=24 | 735 | 0.519119 | Yes |
| 7 | sharing=heads · width=24 | 291 | 0.319995 | Yes |
| 8 | sharing=separate · width=24 | 723 | 0.243751 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 5 and the starter were retrained with the same three new seeds.

| Refit | Starter RMSE ↓ | Selected RMSE ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 1.15726 | 0.659216 | +0.498043 |
| 2 | 1.16666 | 0.962453 | +0.204207 |
| 3 | 1.20714 | 0.957989 | +0.249155 |
| **Mean** | 1.17702 | 0.859886 | **+0.317135** |

Model size changed from 313 to 123 elements (60.7% saved). The quality gate passed.

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 8 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test RMSE ↓ |
|---|---|---:|---:|
| Starter | sharing=concatenate · width=24 | 313 | 1.15971 |
| Reference | sharing=heads · width=10 | 123 | 0.989987 |
| Control | Trial 5 | 123 | 0.989987 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../structured.py) · [All trials](../../../results/search.jsonl#L54) · [Refits](../../../results/refits.jsonl#L54)

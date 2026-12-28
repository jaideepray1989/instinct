# How should a runoff forecast represent irregularly spaced rainfall?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Time series · quality · `transfer.temporal.irregular`

## Experiment

Estimate the current runoff response from the last twelve rainfall events. Each record contains precipitation and elapsed time since the event. Choose a clock representation and how to aggregate past events.

**Objective** · Minimize RMSE.

**Data** · Simulated storm histories with stochastic gaps and a two-timescale drainage response.

**Held-out workload** · Longer dry intervals separate rain events.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| clock | `age` | `log-age`, `index` |
| response | `joint` | `shared`, `decay` |

Run `python -m benchmark.autoresearch show transfer.temporal.irregular` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | clock=age · response=joint | 625 | 0.407415 | Yes |
| **2** ✓ | clock=age · response=decay | 17 | 0.104862 | Yes |
| 3 | clock=log-age · response=shared | 97 | 0.43741 | Yes |
| 4 | clock=index · response=joint | 625 | 0.828031 | Yes |
| 5 | clock=log-age · response=joint | 625 | 0.384711 | Yes |
| 6 | clock=log-age · response=decay | 17 | 0.195525 | Yes |
| 7 | clock=age · response=shared | 97 | 0.315674 | Yes |
| 8 | clock=index · response=decay | 17 | 0.850652 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 2 and the starter were retrained with the same three new seeds.

| Refit | Starter RMSE ↓ | Selected RMSE ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.407851 | 0.226835 | +0.181016 |
| 2 | 0.490204 | 0.148692 | +0.341512 |
| 3 | 0.86676 | 0.105011 | +0.761749 |
| **Mean** | 0.588272 | 0.160179 | **+0.428093** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 9 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test RMSE ↓ |
|---|---|---:|---:|
| Starter | clock=age · response=joint | 625 | 0.608153 |
| Reference | clock=age · response=decay | 17 | 0.162239 |
| Control | Trial 2 | 17 | 0.162239 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../structured.py) · [All trials](../../../results/search.jsonl#L56) · [Refits](../../../results/refits.jsonl#L56)

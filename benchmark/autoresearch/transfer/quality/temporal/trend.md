# How can a forecaster cope with changes in sensor scale and offset?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Time series · quality · `transfer.temporal.trend`

## Experiment

A sensor records a short trend with a weak oscillation and measurement noise. Forecast four future readings from sixteen past readings. All normalization and reference levels must come from the observed window.

**Objective** · Minimize RMSE.

**Data** · Simulated affine drift with randomized sinusoidal perturbations and sensor gain.

**Held-out workload** · New sensors have larger offsets and different amplification.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| coordinates | `raw` | `last`, `standardized`, `increments` |
| body | `linear` | `nonlinear` |

Run `python -m benchmark.autoresearch show transfer.temporal.trend` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | coordinates=raw · body=linear | 68 | 0.272924 | Yes |
| 2 | coordinates=standardized · body=linear | 68 | 0.235687 | Yes |
| 3 | coordinates=raw · body=nonlinear | 508 | 0.164293 | Yes |
| 4 | coordinates=last · body=nonlinear | 508 | 0.130919 | Yes |
| **5** ✓ | coordinates=increments · body=nonlinear | 484 | 0.117866 | Yes |
| 6 | coordinates=increments · body=linear | 64 | 0.129922 | Yes |
| 7 | coordinates=standardized · body=nonlinear | 508 | 0.124118 | Yes |
| 8 | coordinates=last · body=linear | 68 | 0.181592 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 5 and the starter were retrained with the same three new seeds.

| Refit | Starter RMSE ↓ | Selected RMSE ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.496305 | 0.212667 | +0.283638 |
| 2 | 0.526742 | 0.208257 | +0.318486 |
| 3 | 0.551789 | 0.203195 | +0.348594 |
| **Mean** | 0.524945 | 0.208039 | **+0.316906** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 8 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test RMSE ↓ |
|---|---|---:|---:|
| Starter | coordinates=raw · body=linear | 68 | 0.528788 |
| Reference | coordinates=increments · body=nonlinear | 484 | 0.203679 |
| Control | Trial 5 | 484 | 0.203679 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../structured.py) · [All trials](../../../results/search.jsonl#L59) · [Refits](../../../results/refits.jsonl#L59)

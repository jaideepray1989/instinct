# Forecast from a wandering sensor · d12acc6c

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**temporal.increments.d12acc6c** · TEMPORAL · RMSE ↓

Forecast a scalar response from sixteen observed sensor levels with a drifting offset.

**Hypothesis.** An endpoint path can restore level information lost in differencing.

**Alternative.** A change target can depend on earlier drift or volatility rather than the endpoint.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Successive differences instead of the final fifteen levels | 0.654 | 0.344 |
| 2 | Endpoint instead of total trend | 0.549 | 0.654 |
| 3 | Even-index change average instead of mean absolute change | 0.783 | 0.387 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `001` → `101` | +0.1018 [+0.0841, +0.1195] | +0.1056 [+0.0900, +0.1212] | helps |
| Retry | `000` → `001` | -0.5804 [-0.5963, -0.5645] | -0.5713 [-0.5919, -0.5507] | hurts |

The retry edit lost on the first source population. Its signed validation change was -0.3927 [-0.4351, -0.3504] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `000`. Pack two has its best mean at `000`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.27972 | 0.34079 | 0.35710 |
| `001` | 0.77671 | 0.92117 | 0.92841 |
| `010` | 0.32500 | 0.36800 | 0.38035 |
| `011` | 0.77889 | 0.93100 | 0.93572 |
| `100` | 0.43901 | 0.43702 | 0.44538 |
| `101` | 0.68375 | 0.81938 | 0.82281 |
| `110` | 0.35011 | 0.36784 | 0.37694 |
| `111` | 0.65141 | 0.79242 | 0.79527 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

# Forecast from a wandering sensor · a05116c9

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**temporal.increments.a05116c9** · TEMPORAL · RMSE ↓

Forecast a scalar response from sixteen observed sensor levels with a drifting offset.

**Hypothesis.** An endpoint path can restore level information lost in differencing.

**Alternative.** A change target can depend on earlier drift or volatility rather than the endpoint.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Successive differences instead of the final fifteen levels | 0.932 | 0.330 |
| 2 | Endpoint instead of total trend | 0.481 | 0.932 |
| 3 | Even-index change average instead of mean absolute change | 0.083 | 0.429 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `001` → `101` | -0.7605 [-0.7807, -0.7404] | -0.7716 [-0.7930, -0.7502] | hurts |
| Retry | `000` → `001` | -0.1360 [-0.1463, -0.1256] | -0.1327 [-0.1433, -0.1222] | hurts |

The retry edit lost on the first source population. Its signed validation change was -0.3927 [-0.4351, -0.3504] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `000`. Pack two has its best mean at `000`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.32348 | 0.36286 | 0.36699 |
| `001` | 0.50499 | 0.49881 | 0.49974 |
| `010` | 0.37022 | 0.38628 | 0.39073 |
| `011` | 0.53872 | 0.50232 | 0.50445 |
| `100` | 1.14918 | 1.22156 | 1.23005 |
| `101` | 1.30471 | 1.25936 | 1.27134 |
| `110` | 0.36031 | 0.36902 | 0.37874 |
| `111` | 0.50616 | 0.49360 | 0.50229 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

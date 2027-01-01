# Forecast from a wandering sensor · 33b93e31

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**temporal.increments.33b93e31** · TEMPORAL · RMSE ↓

Forecast a scalar response from sixteen observed sensor levels with a drifting offset.

**Hypothesis.** An endpoint path can restore level information lost in differencing.

**Alternative.** A change target can depend on earlier drift or volatility rather than the endpoint.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Successive differences instead of the final fifteen levels | 0.760 | 0.465 |
| 2 | Endpoint instead of total trend | 0.697 | 0.760 |
| 3 | Even-index change average instead of mean absolute change | 0.025 | 0.773 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `001` → `101` | -0.2623 [-0.2764, -0.2482] | -0.2664 [-0.2826, -0.2501] | hurts |
| Retry | `000` → `001` | +0.2734 [+0.2597, +0.2872] | +0.2725 [+0.2555, +0.2896] | helps |

The retry edit lost on the first source population. Its signed validation change was -0.3927 [-0.4351, -0.3504] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `110`. Pack two has its best mean at `110`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.71004 | 0.68624 | 0.68966 |
| `001` | 0.33195 | 0.41279 | 0.41712 |
| `010` | 0.73187 | 0.75404 | 0.76034 |
| `011` | 0.31295 | 0.41141 | 0.41384 |
| `100` | 0.58845 | 0.65898 | 0.66511 |
| `101` | 0.54107 | 0.67509 | 0.68350 |
| `110` | 0.28446 | 0.33861 | 0.34344 |
| `111` | 0.29007 | 0.37267 | 0.37198 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

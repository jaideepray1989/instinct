# Forecast from a wandering sensor · e2494590

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**temporal.increments.e2494590** · TEMPORAL · RMSE ↓

Forecast a scalar response from sixteen observed sensor levels with a drifting offset.

**Hypothesis.** An endpoint path can restore level information lost in differencing.

**Alternative.** A change target can depend on earlier drift or volatility rather than the endpoint.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Successive differences instead of the final fifteen levels | 0.576 | 0.631 |
| 2 | Endpoint instead of total trend | 0.854 | 0.576 |
| 3 | Even-index change average instead of mean absolute change | 0.054 | 0.910 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `001` → `101` | +0.1240 [+0.1079, +0.1401] | +0.1239 [+0.1079, +0.1399] | helps |
| Retry | `000` → `001` | +0.3111 [+0.2858, +0.3364] | +0.3134 [+0.2909, +0.3359] | helps |

The retry edit lost on the first source population. Its signed validation change was -0.3927 [-0.4351, -0.3504] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `111`. Pack two has its best mean at `111`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.82525 | 0.79918 | 0.79761 |
| `001` | 0.47779 | 0.48810 | 0.48421 |
| `010` | 0.93535 | 0.89646 | 0.90573 |
| `011` | 0.45547 | 0.50448 | 0.48742 |
| `100` | 0.38175 | 0.37152 | 0.36284 |
| `101` | 0.37032 | 0.36409 | 0.36030 |
| `110` | 0.34331 | 0.35935 | 0.34937 |
| `111` | 0.33934 | 0.35146 | 0.34258 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

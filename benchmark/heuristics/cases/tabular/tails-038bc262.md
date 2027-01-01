# Predict a response with extreme readings · 038bc262

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**tabular.tails.038bc262** · TABULAR · RMSE ↓

Regress a continuous response from six heavy-tailed channels with independent instrument gains.

**Hypothesis.** Compression can stabilize a learner that needs local thresholds.

**Alternative.** Magnitude in the tail and rare extremes may carry the target.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Signed logarithms instead of hard clipping | 0.823 | 0.733 |
| 2 | Threshold flags instead of mean absolute magnitude | 0.011 | 0.512 |
| 3 | Cyclic neighboring products instead of a peak log channel | 0.757 | 0.166 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `101` → `111` | -0.1528 [-0.1677, -0.1380] | -0.1392 [-0.1523, -0.1261] | hurts |
| Retry | `010` → `011` | -0.1602 [-0.1758, -0.1446] | -0.1761 [-0.1937, -0.1585] | hurts |

The retry edit lost on the first source population. Its signed validation change was -0.2212 [-0.2648, -0.1777] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `000`. Pack two has its best mean at `000`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.31579 | 0.35797 | 0.36713 |
| `001` | 0.33149 | 0.44219 | 0.45991 |
| `010` | 0.35917 | 0.37701 | 0.37922 |
| `011` | 0.46277 | 0.53723 | 0.55531 |
| `100` | 0.38855 | 0.44225 | 0.45191 |
| `101` | 0.48481 | 0.62472 | 0.64375 |
| `110` | 0.43979 | 0.46493 | 0.47039 |
| `111` | 0.64058 | 0.77756 | 0.78294 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

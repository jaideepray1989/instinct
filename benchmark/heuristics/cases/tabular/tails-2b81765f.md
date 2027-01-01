# Predict a response with extreme readings · 2b81765f

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**tabular.tails.2b81765f** · TABULAR · RMSE ↓

Regress a continuous response from six heavy-tailed channels with independent instrument gains.

**Hypothesis.** Compression can stabilize a learner that needs local thresholds.

**Alternative.** Magnitude in the tail and rare extremes may carry the target.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Signed logarithms instead of hard clipping | 0.511 | 0.520 |
| 2 | Threshold flags instead of mean absolute magnitude | 0.421 | 0.408 |
| 3 | Cyclic neighboring products instead of a peak log channel | 0.479 | 0.334 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `101` → `111` | -0.1280 [-0.1398, -0.1162] | -0.1248 [-0.1372, -0.1123] | hurts |
| Retry | `010` → `011` | +0.0959 [+0.0830, +0.1089] | +0.1043 [+0.0909, +0.1176] | helps |

The retry edit lost on the first source population. Its signed validation change was -0.2212 [-0.2648, -0.1777] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `001`. Pack two has its best mean at `001`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.48996 | 0.57979 | 0.59088 |
| `001` | 0.34311 | 0.37960 | 0.38565 |
| `010` | 0.41316 | 0.53758 | 0.54897 |
| `011` | 0.38590 | 0.44165 | 0.44472 |
| `100` | 0.43517 | 0.47036 | 0.47490 |
| `101` | 0.36071 | 0.39193 | 0.39847 |
| `110` | 0.39337 | 0.49563 | 0.49591 |
| `111` | 0.45251 | 0.51993 | 0.52323 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

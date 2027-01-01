# Predict a response with extreme readings · c5db53c1

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**tabular.tails.c5db53c1** · TABULAR · RMSE ↓

Regress a continuous response from six heavy-tailed channels with independent instrument gains.

**Hypothesis.** Compression can stabilize a learner that needs local thresholds.

**Alternative.** Magnitude in the tail and rare extremes may carry the target.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Signed logarithms instead of hard clipping | 0.540 | 0.643 |
| 2 | Threshold flags instead of mean absolute magnitude | 0.584 | 0.835 |
| 3 | Cyclic neighboring products instead of a peak log channel | 0.585 | 0.263 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `101` → `111` | +0.1227 [+0.1087, +0.1366] | +0.1237 [+0.1124, +0.1350] | helps |
| Retry | `010` → `011` | -0.0554 [-0.0656, -0.0453] | -0.0441 [-0.0545, -0.0337] | hurts |

The retry edit lost on the first source population. Its signed validation change was -0.2212 [-0.2648, -0.1777] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `010`. Pack two has its best mean at `010`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.67730 | 0.71353 | 0.71381 |
| `001` | 0.62288 | 0.69322 | 0.69734 |
| `010` | 0.37668 | 0.36951 | 0.37536 |
| `011` | 0.44410 | 0.42496 | 0.41945 |
| `100` | 0.53266 | 0.58398 | 0.58420 |
| `101` | 0.52230 | 0.59878 | 0.59364 |
| `110` | 0.41925 | 0.40254 | 0.40899 |
| `111` | 0.44172 | 0.47610 | 0.46995 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

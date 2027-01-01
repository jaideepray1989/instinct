# Predict a response with extreme readings · aa3936c0

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**tabular.tails.aa3936c0** · TABULAR · RMSE ↓

Regress a continuous response from six heavy-tailed channels with independent instrument gains.

**Hypothesis.** Compression can stabilize a learner that needs local thresholds.

**Alternative.** Magnitude in the tail and rare extremes may carry the target.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Signed logarithms instead of hard clipping | 0.646 | 0.613 |
| 2 | Threshold flags instead of mean absolute magnitude | 0.026 | 0.658 |
| 3 | Cyclic neighboring products instead of a peak log channel | 0.322 | 0.277 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `101` → `111` | +0.1283 [+0.1167, +0.1400] | +0.1253 [+0.1165, +0.1340] | helps |
| Retry | `010` → `011` | +0.0554 [+0.0465, +0.0643] | +0.0661 [+0.0566, +0.0756] | helps |

The retry edit lost on the first source population. Its signed validation change was -0.2212 [-0.2648, -0.1777] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `011`. Pack two has its best mean at `011`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.62883 | 0.63546 | 0.62987 |
| `001` | 0.56520 | 0.56146 | 0.55360 |
| `010` | 0.53223 | 0.41521 | 0.41293 |
| `011` | 0.39241 | 0.35982 | 0.34683 |
| `100` | 0.71344 | 0.57221 | 0.56983 |
| `101` | 0.62719 | 0.54459 | 0.53787 |
| `110` | 0.68107 | 0.43371 | 0.43857 |
| `111` | 0.53549 | 0.41626 | 0.41260 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

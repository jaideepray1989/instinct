# Summarize a translated point cloud · 3dc7d41b

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**sets.cloud.3dc7d41b** · SETS · RMSE ↓

Estimate a scalar property of twelve unordered 2D coordinates with translation and anisotropic scale.

**Hypothesis.** Removing translation can recover intrinsic geometry.

**Alternative.** The centroid or an absolute extremum may locate the object of interest.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Channel spread instead of centroid | 0.882 | 0.287 |
| 2 | Centered covariance instead of raw cross moment | 0.140 | 0.341 |
| 3 | Coordinate spans instead of maxima | 0.762 | 0.258 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `000` → `100` | -0.1304 [-0.1479, -0.1129] | -0.1311 [-0.1484, -0.1138] | hurts |
| Retry | `100` → `110` | +0.0861 [+0.0725, +0.0997] | +0.0986 [+0.0853, +0.1118] | helps |

The retry edit lost on the first source population. Its signed validation change was -0.2713 [-0.3057, -0.2369] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `011`. Pack two has its best mean at `011`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.44646 | 0.44724 | 0.45775 |
| `001` | 0.43263 | 0.42720 | 0.43579 |
| `010` | 0.32645 | 0.34712 | 0.35440 |
| `011` | 0.33482 | 0.34094 | 0.34287 |
| `100` | 0.49850 | 0.57762 | 0.58886 |
| `101` | 0.94477 | 1.15044 | 1.15547 |
| `110` | 0.39721 | 0.49153 | 0.49030 |
| `111` | 0.90895 | 1.09968 | 1.09321 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

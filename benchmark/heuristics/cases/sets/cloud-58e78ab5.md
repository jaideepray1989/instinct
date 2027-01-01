# Summarize a translated point cloud · 58e78ab5

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**sets.cloud.58e78ab5** · SETS · RMSE ↓

Estimate a scalar property of twelve unordered 2D coordinates with translation and anisotropic scale.

**Hypothesis.** Removing translation can recover intrinsic geometry.

**Alternative.** The centroid or an absolute extremum may locate the object of interest.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Channel spread instead of centroid | 0.725 | 0.449 |
| 2 | Centered covariance instead of raw cross moment | 0.336 | 0.203 |
| 3 | Coordinate spans instead of maxima | 0.774 | 0.464 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `000` → `100` | -0.0353 [-0.0437, -0.0270] | -0.0401 [-0.0492, -0.0310] | hurts |
| Retry | `100` → `110` | -0.1234 [-0.1367, -0.1102] | -0.1305 [-0.1448, -0.1162] | hurts |

The retry edit lost on the first source population. Its signed validation change was -0.2713 [-0.3057, -0.2369] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `000`. Pack two has its best mean at `000`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.34799 | 0.35798 | 0.35447 |
| `001` | 0.40940 | 0.40176 | 0.40247 |
| `010` | 0.39337 | 0.36913 | 0.36421 |
| `011` | 0.43936 | 0.40426 | 0.41720 |
| `100` | 0.37827 | 0.39332 | 0.39457 |
| `101` | 1.12640 | 0.99294 | 0.98530 |
| `110` | 0.56601 | 0.51677 | 0.52507 |
| `111` | 1.19992 | 1.09160 | 1.08136 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

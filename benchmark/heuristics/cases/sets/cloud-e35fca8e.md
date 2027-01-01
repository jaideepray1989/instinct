# Summarize a translated point cloud · e35fca8e

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**sets.cloud.e35fca8e** · SETS · RMSE ↓

Estimate a scalar property of twelve unordered 2D coordinates with translation and anisotropic scale.

**Hypothesis.** Removing translation can recover intrinsic geometry.

**Alternative.** The centroid or an absolute extremum may locate the object of interest.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Channel spread instead of centroid | 0.468 | 0.698 |
| 2 | Centered covariance instead of raw cross moment | 0.018 | 0.321 |
| 3 | Coordinate spans instead of maxima | 0.593 | 0.720 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `000` → `100` | +0.1194 [+0.1103, +0.1286] | +0.1234 [+0.1062, +0.1406] | helps |
| Retry | `100` → `110` | +0.0521 [+0.0413, +0.0629] | +0.0495 [+0.0408, +0.0582] | helps |

The retry edit lost on the first source population. Its signed validation change was -0.2713 [-0.3057, -0.2369] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `110`. Pack two has its best mean at `110`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.63323 | 0.53434 | 0.53804 |
| `001` | 0.36840 | 0.42355 | 0.43069 |
| `010` | 0.57994 | 0.49393 | 0.49612 |
| `011` | 0.30722 | 0.38330 | 0.39070 |
| `100` | 0.41934 | 0.41490 | 0.41469 |
| `101` | 0.85159 | 0.77341 | 0.76737 |
| `110` | 0.36200 | 0.36280 | 0.36516 |
| `111` | 0.80701 | 0.75526 | 0.74065 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

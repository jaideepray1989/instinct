# Read a low-resolution foreground · 13428d7c

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**vision.shape.13428d7c** · VISION · RMSE ↓

Estimate foreground response from an 8 by 8 field with a centrally shifted patch and global exposure variation.

**Hypothesis.** Peak pooling can preserve a sparse foreground response.

**Alternative.** A bright background outlier can dominate the maximum and obscure a broad patch.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Quadrant max instead of average pooling | 0.674 | 0.772 |
| 2 | Padded spatial pooling instead of column means | 0.740 | 0.766 |
| 3 | Global contrast instead of center intensity | 0.766 | 0.502 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `001` → `011` | +0.0568 [+0.0424, +0.0712] | +0.0614 [+0.0499, +0.0730] | helps |
| Retry | `100` → `101` | +0.0852 [+0.0713, +0.0992] | +0.0991 [+0.0869, +0.1114] | helps |

The retry edit lost on the first source population. Its signed validation change was -0.0991 [-0.1295, -0.0688] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `011`. Pack two has its best mean at `011`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.64990 | 0.60133 | 0.60828 |
| `001` | 0.41797 | 0.41262 | 0.41271 |
| `010` | 0.54201 | 0.54098 | 0.54149 |
| `011` | 0.35194 | 0.35584 | 0.35129 |
| `100` | 0.46593 | 0.48848 | 0.49902 |
| `101` | 0.43277 | 0.40323 | 0.39989 |
| `110` | 0.42908 | 0.48493 | 0.46925 |
| `111` | 0.40802 | 0.35961 | 0.36240 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

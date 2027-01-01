# Read a low-resolution foreground · df4b8a86

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**vision.shape.df4b8a86** · VISION · RMSE ↓

Estimate foreground response from an 8 by 8 field with a centrally shifted patch and global exposure variation.

**Hypothesis.** Peak pooling can preserve a sparse foreground response.

**Alternative.** A bright background outlier can dominate the maximum and obscure a broad patch.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Quadrant max instead of average pooling | 0.743 | 0.720 |
| 2 | Padded spatial pooling instead of column means | 0.865 | 0.971 |
| 3 | Global contrast instead of center intensity | 0.971 | 0.038 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `001` → `011` | +0.1437 [+0.1270, +0.1604] | +0.1351 [+0.1234, +0.1468] | helps |
| Retry | `100` → `101` | -0.1077 [-0.1164, -0.0991] | -0.1025 [-0.1122, -0.0929] | hurts |

The retry edit lost on the first source population. Its signed validation change was -0.0991 [-0.1295, -0.0688] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `010`. Pack two has its best mean at `010`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.48985 | 0.40371 | 0.40486 |
| `001` | 0.52959 | 0.50770 | 0.50299 |
| `010` | 0.37795 | 0.35027 | 0.34276 |
| `011` | 0.40992 | 0.36400 | 0.36786 |
| `100` | 0.44287 | 0.39715 | 0.40246 |
| `101` | 0.52260 | 0.50489 | 0.50500 |
| `110` | 0.39105 | 0.36063 | 0.35198 |
| `111` | 0.45844 | 0.42070 | 0.42089 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

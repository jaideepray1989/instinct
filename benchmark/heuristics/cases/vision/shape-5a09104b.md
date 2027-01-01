# Read a low-resolution foreground · 5a09104b

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**vision.shape.5a09104b** · VISION · RMSE ↓

Estimate foreground response from an 8 by 8 field with a centrally shifted patch and global exposure variation.

**Hypothesis.** Peak pooling can preserve a sparse foreground response.

**Alternative.** A bright background outlier can dominate the maximum and obscure a broad patch.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Quadrant max instead of average pooling | 0.772 | 0.761 |
| 2 | Padded spatial pooling instead of column means | 0.878 | 0.971 |
| 3 | Global contrast instead of center intensity | 0.971 | 0.059 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `001` → `011` | +0.1062 [+0.0920, +0.1205] | +0.1105 [+0.0987, +0.1223] | helps |
| Retry | `100` → `101` | -0.0810 [-0.0934, -0.0685] | -0.0780 [-0.0839, -0.0721] | hurts |

The retry edit lost on the first source population. Its signed validation change was -0.0991 [-0.1295, -0.0688] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `110`. Pack two has its best mean at `110`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.37123 | 0.40937 | 0.40606 |
| `001` | 0.47177 | 0.48378 | 0.47210 |
| `010` | 0.33719 | 0.35868 | 0.36137 |
| `011` | 0.38378 | 0.37755 | 0.36159 |
| `100` | 0.37558 | 0.38967 | 0.38792 |
| `101` | 0.48674 | 0.47064 | 0.46589 |
| `110` | 0.27503 | 0.35537 | 0.35095 |
| `111` | 0.36718 | 0.39957 | 0.38589 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

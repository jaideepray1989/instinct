# Continue a delimited token block · 5193ac96

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**slm.scope.5193ac96** · SLM · Log loss ↓

Predict a 16-way continuation from twelve symbols with an observed scope boundary.

**Hypothesis.** Reading the boundary exactly can retain a binding lost by averaging.

**Alternative.** A wider scope can matter more than one delimiter or a recent token.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Boundary token instead of a suffix average | 0.531 | 0.571 |
| 2 | Penultimate token instead of the token before the boundary | 0.777 | 0.492 |
| 3 | Final token instead of a prefix average | 0.478 | 0.890 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `000` → `100` | -0.2996 [-0.3481, -0.2512] | -0.3448 [-0.3989, -0.2906] | hurts |
| Retry | `110` → `111` | +0.4813 [+0.4241, +0.5385] | +0.5146 [+0.4316, +0.5976] | helps |

The retry edit lost on the first source population. Its signed validation change was -0.4677 [-0.6417, -0.2936] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `001`. Pack two has its best mean at `001`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 3.63576 | 3.28893 | 3.26509 |
| `001` | 3.42488 | 2.85557 | 2.84394 |
| `010` | 3.96395 | 3.53519 | 3.53504 |
| `011` | 3.52542 | 3.17147 | 3.15371 |
| `100` | 4.20261 | 3.58854 | 3.60988 |
| `101` | 3.48257 | 3.00476 | 3.04565 |
| `110` | 4.75391 | 3.82012 | 3.86722 |
| `111` | 3.87997 | 3.33882 | 3.35264 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

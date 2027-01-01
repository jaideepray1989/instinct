# Encode partially observed measurements · 36dce156

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**tabular.coverage.36dce156** · TABULAR · RMSE ↓

Estimate a continuous response from eight signed readings and a binary observation mask.

**Hypothesis.** A mask branch can distinguish missing readings from measurements near zero.

**Alternative.** Dividing by coverage can amplify sparse observations and erase the meaning of a total.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Rescale zero-filled readings by observed fraction | 0.413 | 0.350 |
| 2 | Use the mask vector instead of a mean with a fixed missing sentinel | 0.743 | 0.335 |
| 3 | Opposite-half differences instead of the maximum | 0.805 | 0.191 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `001` → `101` | -0.0770 [-0.0911, -0.0629] | -0.0702 [-0.0873, -0.0531] | hurts |
| Retry | `100` → `101` | -0.1183 [-0.1303, -0.1063] | -0.1138 [-0.1247, -0.1028] | hurts |

The retry edit lost on the first source population. Its signed validation change was -0.1820 [-0.2030, -0.1609] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `000`. Pack two has its best mean at `000`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.29025 | 0.32538 | 0.33675 |
| `001` | 0.43294 | 0.48257 | 0.50038 |
| `010` | 0.32234 | 0.34226 | 0.34942 |
| `011` | 0.43290 | 0.49300 | 0.49733 |
| `100` | 0.46771 | 0.44126 | 0.45681 |
| `101` | 0.57390 | 0.55958 | 0.57057 |
| `110` | 0.35888 | 0.37932 | 0.38016 |
| `111` | 0.53887 | 0.52432 | 0.53042 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

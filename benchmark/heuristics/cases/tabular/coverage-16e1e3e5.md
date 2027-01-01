# Encode partially observed measurements · 16e1e3e5

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**tabular.coverage.16e1e3e5** · TABULAR · RMSE ↓

Estimate a continuous response from eight signed readings and a binary observation mask.

**Hypothesis.** A mask branch can distinguish missing readings from measurements near zero.

**Alternative.** Dividing by coverage can amplify sparse observations and erase the meaning of a total.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Rescale zero-filled readings by observed fraction | 0.568 | 0.506 |
| 2 | Use the mask vector instead of a mean with a fixed missing sentinel | 0.480 | 0.226 |
| 3 | Opposite-half differences instead of the maximum | 0.443 | 0.390 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `001` → `101` | +0.0364 [+0.0252, +0.0477] | +0.0448 [+0.0347, +0.0550] | helps |
| Retry | `100` → `101` | +0.0445 [+0.0318, +0.0572] | +0.0343 [+0.0237, +0.0450] | helps |

The retry edit lost on the first source population. Its signed validation change was -0.1820 [-0.2030, -0.1609] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `111`. Pack two has its best mean at `111`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.47424 | 0.45438 | 0.44746 |
| `001` | 0.52603 | 0.47620 | 0.47211 |
| `010` | 0.46496 | 0.43523 | 0.42944 |
| `011` | 0.50697 | 0.45191 | 0.44959 |
| `100` | 0.44473 | 0.48427 | 0.46161 |
| `101` | 0.48212 | 0.43979 | 0.42728 |
| `110` | 0.42554 | 0.41743 | 0.41458 |
| `111` | 0.44673 | 0.41347 | 0.40118 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

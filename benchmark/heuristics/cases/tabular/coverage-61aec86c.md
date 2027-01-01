# Encode partially observed measurements · 61aec86c

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**tabular.coverage.61aec86c** · TABULAR · RMSE ↓

Estimate a continuous response from eight signed readings and a binary observation mask.

**Hypothesis.** A mask branch can distinguish missing readings from measurements near zero.

**Alternative.** Dividing by coverage can amplify sparse observations and erase the meaning of a total.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Rescale zero-filled readings by observed fraction | 0.374 | 0.364 |
| 2 | Use the mask vector instead of a mean with a fixed missing sentinel | 0.868 | 0.363 |
| 3 | Opposite-half differences instead of the maximum | 0.836 | 0.130 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `001` → `101` | +0.0769 [+0.0613, +0.0925] | +0.0878 [+0.0724, +0.1033] | helps |
| Retry | `100` → `101` | -0.0850 [-0.0916, -0.0783] | -0.0719 [-0.0830, -0.0608] | hurts |

The retry edit lost on the first source population. Its signed validation change was -0.1820 [-0.2030, -0.1609] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `100`. Pack two has its best mean at `100`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.37248 | 0.41922 | 0.41726 |
| `001` | 0.42293 | 0.51659 | 0.51098 |
| `010` | 0.33693 | 0.42112 | 0.41168 |
| `011` | 0.41134 | 0.51115 | 0.49074 |
| `100` | 0.30889 | 0.35476 | 0.35122 |
| `101` | 0.35924 | 0.43973 | 0.42315 |
| `110` | 0.37572 | 0.38752 | 0.38648 |
| `111` | 0.38385 | 0.48157 | 0.46649 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

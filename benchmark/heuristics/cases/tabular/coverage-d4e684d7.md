# Encode partially observed measurements · d4e684d7

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**tabular.coverage.d4e684d7** · TABULAR · RMSE ↓

Estimate a continuous response from eight signed readings and a binary observation mask.

**Hypothesis.** A mask branch can distinguish missing readings from measurements near zero.

**Alternative.** Dividing by coverage can amplify sparse observations and erase the meaning of a total.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Rescale zero-filled readings by observed fraction | 0.735 | 0.556 |
| 2 | Use the mask vector instead of a mean with a fixed missing sentinel | 0.318 | 0.247 |
| 3 | Opposite-half differences instead of the maximum | 0.124 | 0.650 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `001` → `101` | -0.1261 [-0.1405, -0.1118] | -0.1106 [-0.1226, -0.0987] | hurts |
| Retry | `100` → `101` | +0.0663 [+0.0527, +0.0798] | +0.0512 [+0.0358, +0.0667] | helps |

The retry edit lost on the first source population. Its signed validation change was -0.1820 [-0.2030, -0.1609] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `001`. Pack two has its best mean at `000`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.30281 | 0.33046 | 0.32694 |
| `001` | 0.32407 | 0.32590 | 0.33594 |
| `010` | 0.28688 | 0.34222 | 0.34417 |
| `011` | 0.32450 | 0.34277 | 0.34596 |
| `100` | 0.59999 | 0.51829 | 0.49780 |
| `101` | 0.45208 | 0.45204 | 0.44656 |
| `110` | 0.34541 | 0.38320 | 0.38535 |
| `111` | 0.32523 | 0.38042 | 0.38714 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

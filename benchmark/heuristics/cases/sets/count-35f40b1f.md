# Aggregate a variable-size bag · 35f40b1f

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**sets.count.35f40b1f** · SETS · RMSE ↓

Predict a bag-level quantity from three to fifteen unordered two-channel readings.

**Hypothesis.** A sum readout preserves scale when a bag represents accumulated load.

**Alternative.** The count may be a nuisance for concentration or dispersion targets.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Scaled sums instead of channel means | 0.300 | 0.467 |
| 2 | RMS instead of maxima | 0.484 | 0.466 |
| 3 | Expose size instead of the product of the two means | 0.606 | 0.245 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `100` → `110` | +0.0919 [+0.0797, +0.1041] | +0.1070 [+0.0970, +0.1169] | helps |
| Retry | `110` → `111` | -0.2367 [-0.2515, -0.2218] | -0.2576 [-0.2728, -0.2423] | hurts |

The retry edit lost on the first source population. Its signed validation change was -0.2754 [-0.3156, -0.2352] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `110`. Pack two has its best mean at `110`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.56663 | 0.51010 | 0.51070 |
| `001` | 0.56003 | 0.50391 | 0.51885 |
| `010` | 0.53286 | 0.46957 | 0.46479 |
| `011` | 0.38992 | 0.40653 | 0.40652 |
| `100` | 0.51831 | 0.47443 | 0.48288 |
| `101` | 0.65340 | 0.66553 | 0.67934 |
| `110` | 0.38433 | 0.38249 | 0.37590 |
| `111` | 0.50384 | 0.61917 | 0.63347 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

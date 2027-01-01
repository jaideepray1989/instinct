# Aggregate a variable-size bag · 626c98b4

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**sets.count.626c98b4** · SETS · RMSE ↓

Predict a bag-level quantity from three to fifteen unordered two-channel readings.

**Hypothesis.** A sum readout preserves scale when a bag represents accumulated load.

**Alternative.** The count may be a nuisance for concentration or dispersion targets.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Scaled sums instead of channel means | 0.199 | 0.193 |
| 2 | RMS instead of maxima | 0.456 | 0.736 |
| 3 | Expose size instead of the product of the two means | 0.206 | 0.607 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `100` → `110` | +0.1402 [+0.1274, +0.1529] | +0.1444 [+0.1329, +0.1559] | helps |
| Retry | `110` → `111` | +0.1058 [+0.0975, +0.1140] | +0.0981 [+0.0851, +0.1111] | helps |

The retry edit lost on the first source population. Its signed validation change was -0.2754 [-0.3156, -0.2352] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `011`. Pack two has its best mean at `011`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.54999 | 0.59691 | 0.58544 |
| `001` | 0.44483 | 0.50413 | 0.50784 |
| `010` | 0.60894 | 0.58261 | 0.57342 |
| `011` | 0.32776 | 0.33730 | 0.33600 |
| `100` | 0.58659 | 0.64277 | 0.63552 |
| `101` | 0.62809 | 0.63973 | 0.65059 |
| `110` | 0.49559 | 0.50261 | 0.49112 |
| `111` | 0.36817 | 0.39685 | 0.39305 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

# Aggregate a variable-size bag · 8fca500b

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**sets.count.8fca500b** · SETS · RMSE ↓

Predict a bag-level quantity from three to fifteen unordered two-channel readings.

**Hypothesis.** A sum readout preserves scale when a bag represents accumulated load.

**Alternative.** The count may be a nuisance for concentration or dispersion targets.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Scaled sums instead of channel means | 0.761 | 0.774 |
| 2 | RMS instead of maxima | 0.850 | 0.259 |
| 3 | Expose size instead of the product of the two means | 0.234 | 0.199 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `100` → `110` | -0.2622 [-0.2760, -0.2485] | -0.2638 [-0.2769, -0.2508] | hurts |
| Retry | `110` → `111` | +0.1284 [+0.1141, +0.1427] | +0.1260 [+0.1137, +0.1383] | helps |

The retry edit lost on the first source population. Its signed validation change was -0.2754 [-0.3156, -0.2352] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `001`. Pack two has its best mean at `001`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.39272 | 0.46272 | 0.46473 |
| `001` | 0.39467 | 0.37752 | 0.37943 |
| `010` | 0.67897 | 0.70623 | 0.71026 |
| `011` | 0.44283 | 0.48501 | 0.48973 |
| `100` | 0.43200 | 0.41855 | 0.42343 |
| `101` | 0.49550 | 0.42690 | 0.43047 |
| `110` | 0.75262 | 0.68079 | 0.68727 |
| `111` | 0.57923 | 0.55237 | 0.56126 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

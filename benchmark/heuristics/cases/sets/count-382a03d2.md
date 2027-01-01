# Aggregate a variable-size bag · 382a03d2

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**sets.count.382a03d2** · SETS · RMSE ↓

Predict a bag-level quantity from three to fifteen unordered two-channel readings.

**Hypothesis.** A sum readout preserves scale when a bag represents accumulated load.

**Alternative.** The count may be a nuisance for concentration or dispersion targets.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Scaled sums instead of channel means | 0.383 | 0.449 |
| 2 | RMS instead of maxima | 0.442 | 0.444 |
| 3 | Expose size instead of the product of the two means | 0.805 | 0.009 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `100` → `110` | -0.0711 [-0.0793, -0.0630] | -0.0692 [-0.0768, -0.0617] | hurts |
| Retry | `110` → `111` | -0.3756 [-0.4029, -0.3482] | -0.3392 [-0.3608, -0.3176] | hurts |

The retry edit lost on the first source population. Its signed validation change was -0.2754 [-0.3156, -0.2352] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `100`. Pack two has its best mean at `100`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.34875 | 0.34824 | 0.34556 |
| `001` | 0.45839 | 0.45111 | 0.45599 |
| `010` | 0.41414 | 0.41335 | 0.40954 |
| `011` | 0.58419 | 0.47481 | 0.48364 |
| `100` | 0.33859 | 0.33238 | 0.32553 |
| `101` | 0.70416 | 0.65139 | 0.64467 |
| `110` | 0.43388 | 0.40351 | 0.39474 |
| `111` | 0.82474 | 0.77908 | 0.73397 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

# Calibrate six competing scores · 7caac1fa

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**dnn.slate.7caac1fa** · DNN · RMSE ↓

Predict the relevance of the first candidate from six scores with a shared offset and request-specific scale.

**Hypothesis.** Centering preserves relative preference when a large offset saturates the scorer.

**Alternative.** If the offset predicts absolute relevance, centering can discard useful evidence.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Center before tanh instead of using bounded raw scores | 0.634 | 0.726 |
| 2 | Replace the peak with scale-normalized bounded scores | 0.196 | 0.562 |
| 3 | Replace the scale channel with three bounded pair products | 0.215 | 0.704 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `001` → `101` | +0.0987 [+0.0850, +0.1123] | +0.0838 [+0.0757, +0.0919] | helps |
| Retry | `010` → `011` | +0.2108 [+0.1910, +0.2307] | +0.2339 [+0.2147, +0.2531] | helps |

The retry edit lost on the first source population. Its signed validation change was -0.3680 [-0.4444, -0.2916] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `101`. Pack two has its best mean at `101`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.78650 | 0.80749 | 0.82137 |
| `001` | 0.51024 | 0.49471 | 0.48345 |
| `010` | 0.69182 | 0.72940 | 0.74261 |
| `011` | 0.56461 | 0.51856 | 0.50871 |
| `100` | 0.48106 | 0.45933 | 0.47070 |
| `101` | 0.46018 | 0.39604 | 0.39964 |
| `110` | 0.46998 | 0.47734 | 0.48354 |
| `111` | 0.43895 | 0.43535 | 0.43602 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

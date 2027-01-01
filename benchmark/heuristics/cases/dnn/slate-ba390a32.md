# Calibrate six competing scores · ba390a32

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**dnn.slate.ba390a32** · DNN · RMSE ↓

Predict the relevance of the first candidate from six scores with a shared offset and request-specific scale.

**Hypothesis.** Centering preserves relative preference when a large offset saturates the scorer.

**Alternative.** If the offset predicts absolute relevance, centering can discard useful evidence.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Center before tanh instead of using bounded raw scores | 0.737 | 0.537 |
| 2 | Replace the peak with scale-normalized bounded scores | 0.466 | 0.695 |
| 3 | Replace the scale channel with three bounded pair products | 0.166 | 0.097 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `001` → `101` | -0.0954 [-0.1141, -0.0767] | -0.1010 [-0.1188, -0.0833] | hurts |
| Retry | `010` → `011` | -0.1074 [-0.1218, -0.0930] | -0.1033 [-0.1149, -0.0918] | hurts |

The retry edit lost on the first source population. Its signed validation change was -0.3680 [-0.4444, -0.2916] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `110`. Pack two has its best mean at `110`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.60657 | 0.57165 | 0.56270 |
| `001` | 0.57676 | 0.55705 | 0.55849 |
| `010` | 0.53599 | 0.55103 | 0.54833 |
| `011` | 0.58303 | 0.65846 | 0.65168 |
| `100` | 0.64066 | 0.60557 | 0.60664 |
| `101` | 0.78707 | 0.65247 | 0.65952 |
| `110` | 0.56595 | 0.52990 | 0.52050 |
| `111` | 0.66381 | 0.68499 | 0.68553 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

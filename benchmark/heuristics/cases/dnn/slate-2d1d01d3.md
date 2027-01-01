# Calibrate six competing scores · 2d1d01d3

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**dnn.slate.2d1d01d3** · DNN · RMSE ↓

Predict the relevance of the first candidate from six scores with a shared offset and request-specific scale.

**Hypothesis.** Centering preserves relative preference when a large offset saturates the scorer.

**Alternative.** If the offset predicts absolute relevance, centering can discard useful evidence.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Center before tanh instead of using bounded raw scores | 0.633 | 0.379 |
| 2 | Replace the peak with scale-normalized bounded scores | 0.415 | 0.589 |
| 3 | Replace the scale channel with three bounded pair products | 0.012 | 0.585 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `001` → `101` | -0.1013 [-0.1147, -0.0880] | -0.1013 [-0.1147, -0.0879] | hurts |
| Retry | `010` → `011` | +0.1579 [+0.1376, +0.1783] | +0.1429 [+0.1275, +0.1584] | helps |

The retry edit lost on the first source population. Its signed validation change was -0.3680 [-0.4444, -0.2916] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `001`. Pack two has its best mean at `001`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.59593 | 0.70035 | 0.70032 |
| `001` | 0.28226 | 0.45042 | 0.44708 |
| `010` | 0.57982 | 0.65381 | 0.64636 |
| `011` | 0.35169 | 0.49587 | 0.50342 |
| `100` | 0.38580 | 0.50795 | 0.50820 |
| `101` | 0.38269 | 0.55173 | 0.54837 |
| `110` | 0.41551 | 0.51278 | 0.50920 |
| `111` | 0.39011 | 0.53122 | 0.53021 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

# Match a query to a candidate · 85d31abf

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**dnn.match.85d31abf** · DNN · RMSE ↓

Predict compatibility from two correlated five-dimensional embeddings with varying magnitudes.

**Hypothesis.** A product path makes coordinate agreement explicit.

**Alternative.** Magnitude and the direction of a mismatch can matter even for highly aligned embeddings.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Signed instead of absolute differences | 0.365 | 0.409 |
| 2 | Coordinate products instead of sums | 0.265 | 0.183 |
| 3 | Normalized products instead of the two vector magnitudes | 0.605 | 0.106 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `000` → `010` | -0.0913 [-0.1012, -0.0814] | -0.0927 [-0.1041, -0.0812] | hurts |
| Retry | `100` → `101` | -0.2634 [-0.2760, -0.2507] | -0.2580 [-0.2687, -0.2474] | hurts |

The retry edit lost on the first source population. Its signed validation change was -0.2111 [-0.2414, -0.1808] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `100`. Pack two has its best mean at `100`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.54668 | 0.57261 | 0.57148 |
| `001` | 0.76029 | 0.70641 | 0.72376 |
| `010` | 0.73902 | 0.66393 | 0.66414 |
| `011` | 0.92927 | 0.76924 | 0.78617 |
| `100` | 0.33648 | 0.39952 | 0.39827 |
| `101` | 0.57446 | 0.66288 | 0.65629 |
| `110` | 0.36875 | 0.46707 | 0.46721 |
| `111` | 0.67453 | 0.70480 | 0.71239 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

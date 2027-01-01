# Match a query to a candidate · 1fdaac70

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**dnn.match.1fdaac70** · DNN · RMSE ↓

Predict compatibility from two correlated five-dimensional embeddings with varying magnitudes.

**Hypothesis.** A product path makes coordinate agreement explicit.

**Alternative.** Magnitude and the direction of a mismatch can matter even for highly aligned embeddings.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Signed instead of absolute differences | 0.446 | 0.358 |
| 2 | Coordinate products instead of sums | 0.258 | 0.610 |
| 3 | Normalized products instead of the two vector magnitudes | 0.055 | 0.568 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `000` → `010` | +0.0916 [+0.0823, +0.1010] | +0.0924 [+0.0793, +0.1055] | helps |
| Retry | `100` → `101` | +0.2479 [+0.2304, +0.2655] | +0.2379 [+0.2205, +0.2554] | helps |

The retry edit lost on the first source population. Its signed validation change was -0.2111 [-0.2414, -0.1808] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `111`. Pack two has its best mean at `111`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.53884 | 0.55207 | 0.56055 |
| `001` | 0.37497 | 0.43715 | 0.43793 |
| `010` | 0.43696 | 0.46046 | 0.46818 |
| `011` | 0.37693 | 0.40927 | 0.41174 |
| `100` | 0.68058 | 0.64998 | 0.64077 |
| `101` | 0.31701 | 0.40203 | 0.40283 |
| `110` | 0.36557 | 0.41223 | 0.42106 |
| `111` | 0.33424 | 0.35267 | 0.36291 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

# Match a query to a candidate · cff576e4

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**dnn.match.cff576e4** · DNN · RMSE ↓

Predict compatibility from two correlated five-dimensional embeddings with varying magnitudes.

**Hypothesis.** A product path makes coordinate agreement explicit.

**Alternative.** Magnitude and the direction of a mismatch can matter even for highly aligned embeddings.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Signed instead of absolute differences | 0.229 | 0.613 |
| 2 | Coordinate products instead of sums | 0.180 | 0.383 |
| 3 | Normalized products instead of the two vector magnitudes | 0.237 | 0.392 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `000` → `010` | -0.1273 [-0.1408, -0.1138] | -0.1229 [-0.1329, -0.1129] | hurts |
| Retry | `100` → `101` | +0.1178 [+0.1030, +0.1326] | +0.1262 [+0.1143, +0.1382] | helps |

The retry edit lost on the first source population. Its signed validation change was -0.2111 [-0.2414, -0.1808] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `101`. Pack two has its best mean at `101`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.72277 | 0.65128 | 0.64081 |
| `001` | 0.73839 | 0.64636 | 0.64007 |
| `010` | 0.72006 | 0.77857 | 0.76373 |
| `011` | 0.74682 | 0.78622 | 0.77616 |
| `100` | 0.58717 | 0.53194 | 0.53698 |
| `101` | 0.40944 | 0.41413 | 0.41074 |
| `110` | 0.53621 | 0.51998 | 0.50923 |
| `111` | 0.49650 | 0.54054 | 0.54087 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

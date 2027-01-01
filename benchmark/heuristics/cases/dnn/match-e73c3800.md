# Match a query to a candidate · e73c3800

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**dnn.match.e73c3800** · DNN · RMSE ↓

Predict compatibility from two correlated five-dimensional embeddings with varying magnitudes.

**Hypothesis.** A product path makes coordinate agreement explicit.

**Alternative.** Magnitude and the direction of a mismatch can matter even for highly aligned embeddings.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Signed instead of absolute differences | 0.106 | 0.124 |
| 2 | Coordinate products instead of sums | 0.168 | 0.486 |
| 3 | Normalized products instead of the two vector magnitudes | 0.674 | 0.345 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `000` → `010` | +0.0727 [+0.0650, +0.0804] | +0.0722 [+0.0612, +0.0831] | helps |
| Retry | `100` → `101` | -0.1632 [-0.1809, -0.1455] | -0.1642 [-0.1814, -0.1470] | hurts |

The retry edit lost on the first source population. Its signed validation change was -0.2111 [-0.2414, -0.1808] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `010`. Pack two has its best mean at `010`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.48639 | 0.44827 | 0.44901 |
| `001` | 0.61878 | 0.59927 | 0.60311 |
| `010` | 0.38299 | 0.37555 | 0.37682 |
| `011` | 0.56359 | 0.54145 | 0.55060 |
| `100` | 0.50290 | 0.50102 | 0.48986 |
| `101` | 0.54786 | 0.66424 | 0.65404 |
| `110` | 0.40087 | 0.40563 | 0.40286 |
| `111` | 0.65800 | 0.66035 | 0.66648 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

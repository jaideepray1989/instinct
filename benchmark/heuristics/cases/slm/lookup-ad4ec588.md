# Read the value at a queried address · ad4ec588

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**slm.lookup.ad4ec588** · SLM · Log loss ↓

Predict one of 16 symbols from eight distinct keys, their symbols and a query. Records form a ring.

**Hypothesis.** A shifted readout can align the attended key with its payload.

**Alternative.** Moving the address can destroy direct copy behavior when the key already points at its value.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Read the successor instead of the matching symbol | 0.397 | 1.000 |
| 2 | Last instead of first symbol skip | 0.448 | 0.438 |
| 3 | Query identity instead of a bag of symbols | 0.460 | 0.655 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `001` → `011` | +0.2375 [+0.1807, +0.2943] | +0.1429 [+0.0918, +0.1939] | helps |
| Retry | `010` → `011` | +0.3760 [+0.3364, +0.4156] | +0.3624 [+0.3065, +0.4182] | helps |

The retry edit lost on the first source population. Its signed validation change was -0.2434 [-0.3483, -0.1385] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `111`. Pack two has its best mean at `111`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 3.56957 | 3.63405 | 3.60841 |
| `001` | 3.84764 | 3.31551 | 3.25739 |
| `010` | 3.14182 | 3.45406 | 3.47691 |
| `011` | 3.36066 | 3.07802 | 3.11452 |
| `100` | 3.23772 | 3.19082 | 3.19995 |
| `101` | 3.23681 | 2.73225 | 2.72914 |
| `110` | 3.05192 | 3.02169 | 3.08545 |
| `111` | 2.96328 | 2.51704 | 2.60187 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

# Read the value at a queried address · eedd9266

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**slm.lookup.eedd9266** · SLM · Log loss ↓

Predict one of 16 symbols from eight distinct keys, their symbols and a query. Records form a ring.

**Hypothesis.** A shifted readout can align the attended key with its payload.

**Alternative.** Moving the address can destroy direct copy behavior when the key already points at its value.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Read the successor instead of the matching symbol | 0.570 | 0.597 |
| 2 | Last instead of first symbol skip | 0.454 | 0.441 |
| 3 | Query identity instead of a bag of symbols | 0.551 | 0.353 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `001` → `011` | +0.1303 [+0.0851, +0.1755] | +0.2047 [+0.1587, +0.2507] | helps |
| Retry | `010` → `011` | -0.1625 [-0.2066, -0.1184] | -0.1479 [-0.1857, -0.1101] | hurts |

The retry edit lost on the first source population. Its signed validation change was -0.2434 [-0.3483, -0.1385] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `110`. Pack two has its best mean at `110`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 3.63075 | 3.36738 | 3.39712 |
| `001` | 4.14724 | 3.60790 | 3.64084 |
| `010` | 3.39417 | 3.31514 | 3.28823 |
| `011` | 3.75710 | 3.47762 | 3.43611 |
| `100` | 3.19888 | 3.23639 | 3.28147 |
| `101` | 3.57717 | 3.42745 | 3.46501 |
| `110` | 2.95396 | 3.16963 | 3.17059 |
| `111` | 3.07602 | 3.30425 | 3.26070 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

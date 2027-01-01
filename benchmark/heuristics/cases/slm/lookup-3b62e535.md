# Read the value at a queried address · 3b62e535

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**slm.lookup.3b62e535** · SLM · Log loss ↓

Predict one of 16 symbols from eight distinct keys, their symbols and a query. Records form a ring.

**Hypothesis.** A shifted readout can align the attended key with its payload.

**Alternative.** Moving the address can destroy direct copy behavior when the key already points at its value.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Read the successor instead of the matching symbol | 0.700 | 0.377 |
| 2 | Last instead of first symbol skip | 0.655 | 0.562 |
| 3 | Query identity instead of a bag of symbols | 0.398 | 0.515 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `001` → `011` | -0.2622 [-0.3157, -0.2087] | -0.2956 [-0.3443, -0.2470] | hurts |
| Retry | `010` → `011` | +0.1280 [+0.0624, +0.1936] | +0.0950 [+0.0589, +0.1311] | helps |

The retry edit lost on the first source population. Its signed validation change was -0.2434 [-0.3483, -0.1385] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `001`. Pack two has its best mean at `001`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 3.16241 | 3.33126 | 3.35052 |
| `001` | 3.62544 | 3.12732 | 3.15181 |
| `010` | 3.68377 | 3.51755 | 3.54246 |
| `011` | 3.87431 | 3.38954 | 3.44746 |
| `100` | 3.61129 | 3.42837 | 3.40684 |
| `101` | 3.51662 | 3.22076 | 3.23355 |
| `110` | 3.70984 | 3.58646 | 3.61704 |
| `111` | 4.06080 | 3.48277 | 3.53219 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

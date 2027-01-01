# Route retrieval through a category · 096fbbf3

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**gr.routes.096fbbf3** · GR · NDCG@10 ↑

Rank 16 next items in four categories from twelve interactions with unequal quality.

**Hypothesis.** Category filtering can focus retrieval when a user returns to the same topic.

**Alternative.** Filtering may discard a high-quality item outside the latest category.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Restrict quality-weighted votes to the last category | 0.572 | 0.526 |
| 2 | Use the penultimate instead of the first item | 0.836 | 0.377 |
| 3 | Replace category votes with a recency ramp | 0.571 | 0.473 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `000` → `100` | -0.0415 [-0.0471, -0.0360] | -0.0451 [-0.0489, -0.0413] | hurts |
| Retry | `100` → `110` | -0.2510 [-0.2601, -0.2420] | -0.2479 [-0.2540, -0.2418] | hurts |

The retry edit lost on the first source population. Its signed validation change was -0.3993 [-0.4190, -0.3797] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `001`. Pack two has its best mean at `001`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.62682 | 0.61472 | 0.61913 |
| `001` | 0.64078 | 0.62267 | 0.62817 |
| `010` | 0.41972 | 0.43034 | 0.43692 |
| `011` | 0.43454 | 0.43507 | 0.44206 |
| `100` | 0.54485 | 0.57321 | 0.57403 |
| `101` | 0.58150 | 0.58291 | 0.58759 |
| `110` | 0.25272 | 0.32216 | 0.32611 |
| `111` | 0.29581 | 0.33975 | 0.34267 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

# Route retrieval through a category · 0ee9a3ed

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**gr.routes.0ee9a3ed** · GR · NDCG@10 ↑

Rank 16 next items in four categories from twelve interactions with unequal quality.

**Hypothesis.** Category filtering can focus retrieval when a user returns to the same topic.

**Alternative.** Filtering may discard a high-quality item outside the latest category.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Restrict quality-weighted votes to the last category | 0.468 | 0.849 |
| 2 | Use the penultimate instead of the first item | 0.397 | 0.578 |
| 3 | Replace category votes with a recency ramp | 0.681 | 0.594 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `000` → `100` | +0.0247 [+0.0202, +0.0293] | +0.0233 [+0.0189, +0.0277] | helps |
| Retry | `100` → `110` | +0.0266 [+0.0213, +0.0319] | +0.0259 [+0.0196, +0.0323] | helps |

The retry edit lost on the first source population. Its signed validation change was -0.3993 [-0.4190, -0.3797] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `111`. Pack two has its best mean at `111`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.38663 | 0.51806 | 0.51111 |
| `001` | 0.42271 | 0.46800 | 0.46518 |
| `010` | 0.51836 | 0.53962 | 0.53855 |
| `011` | 0.48039 | 0.47340 | 0.47901 |
| `100` | 0.44748 | 0.54280 | 0.53441 |
| `101` | 0.45641 | 0.55626 | 0.55210 |
| `110` | 0.54525 | 0.56939 | 0.56034 |
| `111` | 0.54568 | 0.57495 | 0.57329 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

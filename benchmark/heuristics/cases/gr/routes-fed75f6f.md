# Route retrieval through a category · fed75f6f

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**gr.routes.fed75f6f** · GR · NDCG@10 ↑

Rank 16 next items in four categories from twelve interactions with unequal quality.

**Hypothesis.** Category filtering can focus retrieval when a user returns to the same topic.

**Alternative.** Filtering may discard a high-quality item outside the latest category.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Restrict quality-weighted votes to the last category | 0.584 | 0.518 |
| 2 | Use the penultimate instead of the first item | 0.397 | 0.602 |
| 3 | Replace category votes with a recency ramp | 0.478 | 0.436 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `000` → `100` | -0.0488 [-0.0550, -0.0427] | -0.0492 [-0.0544, -0.0440] | hurts |
| Retry | `100` → `110` | +0.0697 [+0.0608, +0.0787] | +0.0709 [+0.0633, +0.0785] | helps |

The retry edit lost on the first source population. Its signed validation change was -0.3993 [-0.4190, -0.3797] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `010`. Pack two has its best mean at `010`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.41101 | 0.46678 | 0.46492 |
| `001` | 0.46430 | 0.48021 | 0.48033 |
| `010` | 0.50921 | 0.52091 | 0.51456 |
| `011` | 0.52819 | 0.51398 | 0.51101 |
| `100` | 0.38770 | 0.41793 | 0.41572 |
| `101` | 0.45146 | 0.46072 | 0.45872 |
| `110` | 0.52872 | 0.48767 | 0.48660 |
| `111` | 0.50285 | 0.49987 | 0.49949 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

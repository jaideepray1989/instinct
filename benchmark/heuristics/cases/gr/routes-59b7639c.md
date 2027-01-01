# Route retrieval through a category · 59b7639c

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**gr.routes.59b7639c** · GR · NDCG@10 ↑

Rank 16 next items in four categories from twelve interactions with unequal quality.

**Hypothesis.** Category filtering can focus retrieval when a user returns to the same topic.

**Alternative.** Filtering may discard a high-quality item outside the latest category.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Restrict quality-weighted votes to the last category | 0.584 | 0.741 |
| 2 | Use the penultimate instead of the first item | 0.527 | 0.478 |
| 3 | Replace category votes with a recency ramp | 0.723 | 0.421 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `000` → `100` | +0.0162 [+0.0108, +0.0216] | +0.0171 [+0.0116, +0.0225] | helps |
| Retry | `100` → `110` | -0.0754 [-0.0830, -0.0679] | -0.0742 [-0.0804, -0.0680] | hurts |

The retry edit lost on the first source population. Its signed validation change was -0.3993 [-0.4190, -0.3797] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `101`. Pack two has its best mean at `101`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.57422 | 0.56362 | 0.55871 |
| `001` | 0.58188 | 0.51433 | 0.51688 |
| `010` | 0.49468 | 0.49617 | 0.49441 |
| `011` | 0.43764 | 0.44051 | 0.44760 |
| `100` | 0.66418 | 0.57982 | 0.57578 |
| `101` | 0.59504 | 0.58326 | 0.58567 |
| `110` | 0.48559 | 0.50437 | 0.50157 |
| `111` | 0.49287 | 0.50379 | 0.50602 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

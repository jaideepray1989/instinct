# Retrieve from a changing session · 6ab79424

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**gr.event.6ab79424** · GR · NDCG@10 ↑

Rank 16 possible next items from twelve plays and a noisy relevance cue per play.

**Hypothesis.** Suppressing low-cue events can isolate the listener’s current intent.

**Alternative.** The next item may repeat an early play or the endpoint regardless of the cue.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Softmax cue weighting instead of a full uniform histogram | 0.453 | 0.442 |
| 2 | Average the last four instead of the first four items | 0.321 | 0.594 |
| 3 | Cue-weighted last four instead of the last item | 0.441 | 0.515 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `001` → `101` | -0.0291 [-0.0339, -0.0243] | -0.0284 [-0.0331, -0.0236] | hurts |
| Retry | `000` → `001` | +0.0325 [+0.0263, +0.0386] | +0.0348 [+0.0294, +0.0402] | helps |

The retry edit lost on the first source population. Its signed validation change was -0.1188 [-0.1562, -0.0814] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `011`. Pack two has its best mean at `011`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.32449 | 0.37727 | 0.37932 |
| `001` | 0.44582 | 0.40973 | 0.41410 |
| `010` | 0.42746 | 0.43065 | 0.43401 |
| `011` | 0.46801 | 0.43579 | 0.44335 |
| `100` | 0.38837 | 0.35013 | 0.35175 |
| `101` | 0.42330 | 0.38060 | 0.38573 |
| `110` | 0.45136 | 0.41572 | 0.41934 |
| `111` | 0.46858 | 0.41897 | 0.42593 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

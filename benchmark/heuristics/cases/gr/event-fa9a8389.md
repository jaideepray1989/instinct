# Retrieve from a changing session · fa9a8389

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**gr.event.fa9a8389** · GR · NDCG@10 ↑

Rank 16 possible next items from twelve plays and a noisy relevance cue per play.

**Hypothesis.** Suppressing low-cue events can isolate the listener’s current intent.

**Alternative.** The next item may repeat an early play or the endpoint regardless of the cue.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Softmax cue weighting instead of a full uniform histogram | 0.509 | 0.736 |
| 2 | Average the last four instead of the first four items | 0.317 | 0.499 |
| 3 | Cue-weighted last four instead of the last item | 0.621 | 0.553 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `001` → `101` | +0.0340 [+0.0291, +0.0388] | +0.0355 [+0.0304, +0.0406] | helps |
| Retry | `000` → `001` | -0.0477 [-0.0554, -0.0400] | -0.0544 [-0.0617, -0.0471] | hurts |

The retry edit lost on the first source population. Its signed validation change was -0.1188 [-0.1562, -0.0814] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `110`. Pack two has its best mean at `110`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.51020 | 0.46681 | 0.46897 |
| `001` | 0.37260 | 0.41911 | 0.41456 |
| `010` | 0.47527 | 0.47704 | 0.47553 |
| `011` | 0.41337 | 0.42602 | 0.42466 |
| `100` | 0.50284 | 0.51750 | 0.51809 |
| `101` | 0.40357 | 0.45307 | 0.45007 |
| `110` | 0.48857 | 0.52508 | 0.52170 |
| `111` | 0.40913 | 0.47021 | 0.46673 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

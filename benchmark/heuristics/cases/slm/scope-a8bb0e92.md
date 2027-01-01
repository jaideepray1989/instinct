# Continue a delimited token block · a8bb0e92

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**slm.scope.a8bb0e92** · SLM · Log loss ↓

Predict a 16-way continuation from twelve symbols with an observed scope boundary.

**Hypothesis.** Reading the boundary exactly can retain a binding lost by averaging.

**Alternative.** A wider scope can matter more than one delimiter or a recent token.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Boundary token instead of a suffix average | 0.537 | 0.937 |
| 2 | Penultimate token instead of the token before the boundary | 0.410 | 0.469 |
| 3 | Final token instead of a prefix average | 0.509 | 0.475 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `000` → `100` | +0.6604 [+0.6011, +0.7197] | +0.6668 [+0.6135, +0.7200] | helps |
| Retry | `110` → `111` | +0.2630 [+0.2085, +0.3176] | +0.3569 [+0.3148, +0.3990] | helps |

The retry edit lost on the first source population. Its signed validation change was -0.4677 [-0.6417, -0.2936] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `101`. Pack two has its best mean at `101`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 3.22769 | 3.40087 | 3.46166 |
| `001` | 3.55386 | 3.43036 | 3.42685 |
| `010` | 3.15050 | 3.47258 | 3.49971 |
| `011` | 3.42899 | 3.39208 | 3.35881 |
| `100` | 2.96615 | 2.74051 | 2.79488 |
| `101` | 2.41564 | 2.53607 | 2.51470 |
| `110` | 2.68026 | 2.80305 | 2.88555 |
| `111` | 2.27943 | 2.54002 | 2.52867 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

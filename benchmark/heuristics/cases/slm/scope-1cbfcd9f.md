# Continue a delimited token block · 1cbfcd9f

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**slm.scope.1cbfcd9f** · SLM · Log loss ↓

Predict a 16-way continuation from twelve symbols with an observed scope boundary.

**Hypothesis.** Reading the boundary exactly can retain a binding lost by averaging.

**Alternative.** A wider scope can matter more than one delimiter or a recent token.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Boundary token instead of a suffix average | 0.464 | 0.593 |
| 2 | Penultimate token instead of the token before the boundary | 0.608 | 0.393 |
| 3 | Final token instead of a prefix average | 0.402 | 0.420 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `000` → `100` | +0.4298 [+0.3727, +0.4870] | +0.4611 [+0.4153, +0.5069] | helps |
| Retry | `110` → `111` | -0.3534 [-0.4090, -0.2978] | -0.3643 [-0.4322, -0.2963] | hurts |

The retry edit lost on the first source population. Its signed validation change was -0.4677 [-0.6417, -0.2936] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `100`. Pack two has its best mean at `100`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 3.29697 | 3.19636 | 3.21329 |
| `001` | 3.44259 | 3.34336 | 3.32731 |
| `010` | 4.09921 | 3.49905 | 3.58336 |
| `011` | 4.35426 | 3.73929 | 3.79196 |
| `100` | 2.63181 | 2.76653 | 2.75223 |
| `101` | 2.57251 | 2.95159 | 2.88586 |
| `110` | 3.03590 | 3.07237 | 3.15380 |
| `111` | 3.86917 | 3.42575 | 3.51805 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

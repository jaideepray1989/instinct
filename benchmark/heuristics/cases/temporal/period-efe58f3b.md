# Pool three noisy cycles · efe58f3b

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**temporal.period.efe58f3b** · TEMPORAL · RMSE ↓

Forecast a scalar from three aligned cycles of eight readings, with drift across cycles.

**Hypothesis.** Phase averaging can remove independent observation noise.

**Alternative.** A shift in the most recent cycle or a one-sided excursion can be predictive.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Mean cycle instead of the latest cycle | 0.788 | 0.622 |
| 2 | Last-minus-first phase vector instead of three cycle means | 0.824 | 0.835 |
| 3 | Phase maxima instead of minima | 0.555 | 0.596 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `000` → `010` | +0.1709 [+0.1592, +0.1827] | +0.1732 [+0.1620, +0.1845] | helps |
| Retry | `010` → `011` | +0.0605 [+0.0439, +0.0771] | +0.0693 [+0.0534, +0.0852] | helps |

The retry edit lost on the first source population. Its signed validation change was -0.2123 [-0.2414, -0.1832] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `111`. Pack two has its best mean at `111`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.60057 | 0.61016 | 0.61302 |
| `001` | 0.43748 | 0.56514 | 0.56673 |
| `010` | 0.40008 | 0.43923 | 0.43978 |
| `011` | 0.33111 | 0.37878 | 0.37045 |
| `100` | 0.69703 | 0.71998 | 0.72866 |
| `101` | 0.65310 | 0.68845 | 0.69700 |
| `110` | 0.36158 | 0.40655 | 0.40513 |
| `111` | 0.37868 | 0.37199 | 0.36788 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

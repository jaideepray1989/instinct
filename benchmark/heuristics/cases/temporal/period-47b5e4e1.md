# Pool three noisy cycles · 47b5e4e1

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**temporal.period.47b5e4e1** · TEMPORAL · RMSE ↓

Forecast a scalar from three aligned cycles of eight readings, with drift across cycles.

**Hypothesis.** Phase averaging can remove independent observation noise.

**Alternative.** A shift in the most recent cycle or a one-sided excursion can be predictive.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Mean cycle instead of the latest cycle | 0.750 | 0.704 |
| 2 | Last-minus-first phase vector instead of three cycle means | 0.830 | 0.615 |
| 3 | Phase maxima instead of minima | 0.705 | 0.620 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `000` → `010` | -0.0823 [-0.0975, -0.0670] | -0.0926 [-0.1052, -0.0799] | hurts |
| Retry | `010` → `011` | -0.0758 [-0.0946, -0.0571] | -0.0916 [-0.1033, -0.0799] | hurts |

The retry edit lost on the first source population. Its signed validation change was -0.2123 [-0.2414, -0.1832] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `000`. Pack two has its best mean at `000`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.38465 | 0.39273 | 0.38927 |
| `001` | 0.49893 | 0.49697 | 0.49040 |
| `010` | 0.51508 | 0.47498 | 0.48184 |
| `011` | 0.48902 | 0.55080 | 0.57345 |
| `100` | 0.42879 | 0.43731 | 0.42891 |
| `101` | 0.50211 | 0.49776 | 0.48413 |
| `110` | 0.41657 | 0.42833 | 0.42356 |
| `111` | 0.40612 | 0.47981 | 0.49099 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

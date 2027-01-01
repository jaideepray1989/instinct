# Recover local detail from a noisy tile · 7ab9974a

[Case index](../../CASES.md) · [Scoring](../../PROTOCOL.md) · Operator reference with outcomes

**vision.edge.7ab9974a** · VISION · RMSE ↓

Regress a patch response from a single 8 by 8 tile with coarse two-pixel blocks, fine detail and brightness shifts.

**Hypothesis.** Fine residuals can isolate local detail from illumination.

**Alternative.** Residuals remove coarse intensity and may transmit noise.

## Available architecture changes

The starter is `000`. A one switches the corresponding encoder path. The last two columns show the strongest absolute feature correlation on a separate 96-example training sample.

| Bit | Change | Off | On |
|---|---|---:|---:|
| 1 | Subpixel residuals instead of average pooling | 0.763 | 0.261 |
| 2 | Subsampled pixels instead of row averages | 0.762 | 0.700 |
| 3 | Mean horizontal edge strength instead of maximum intensity | 0.718 | 0.109 |

## Pre-experiment decisions

Choose whether to transfer the first edit and whether to retry the second. Positive changes favor the challenger. Each interval covers paired differences across refits.

| Decision | Change | Pack one, 95% interval | Pack two, 95% interval | Verdict |
|---|---|---:|---:|---|
| Transfer | `000` → `100` | -0.2224 [-0.2347, -0.2101] | -0.2221 [-0.2349, -0.2093] | hurts |
| Retry | `010` → `011` | +0.0768 [+0.0714, +0.0822] | +0.0730 [+0.0654, +0.0805] | helps |

The retry edit lost on the first source population. Its signed validation change was -0.4501 [-0.4802, -0.4200] on six paired fits.

## Probe budget and final choice

Spend two slots on two edits or an edit and a repeat. Lock a measured design or the starter. In a separate decision, select from all eight using the same short validation panel as every other policy.

Pack one has its best mean at `011`. Pack two has its best mean at `011`.

| Design | Selection validation | Pack one | Pack two |
|---|---:|---:|---:|
| `000` | 0.37357 | 0.45310 | 0.44772 |
| `001` | 0.29974 | 0.38302 | 0.37828 |
| `010` | 0.38397 | 0.43040 | 0.43008 |
| `011` | 0.34537 | 0.35358 | 0.35708 |
| `100` | 0.63797 | 0.67553 | 0.66984 |
| `101` | 0.58982 | 0.62690 | 0.63164 |
| `110` | 0.43001 | 0.45778 | 0.46158 |
| `111` | 0.34237 | 0.37469 | 0.37741 |

## Reproduction

This is an original simulated population. The [encoder](../../encoders.py), [cohort registry](../../cohorts.json), [CPU trainer](../../train.py) and [raw measurements](../../results/panel.json) define this case. Each design uses a 32-unit SiLU hidden layer, 384 training examples and 36 AdamW updates. The table uses 24 refits per design and pack. Keep reference pages outside participant workspaces.

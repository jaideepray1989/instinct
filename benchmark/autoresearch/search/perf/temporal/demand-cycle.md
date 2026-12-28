# Can a compact model forecast several points of the next demand cycle?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Time series · perf · `search.temporal.demand-cycle`

## Experiment

From three consecutive eight-sample cycles forecast the next four demand readings. Compare linear and hidden-layer mappings and choose whether to forecast changes relative to the previous cycle. No future readings are available.

**Objective** · Minimize model elements. Mean RMSE may worsen by at most 5% relative against the paired starter.

**Data** · Simulated cyclic demand with independent phases, random harmonics, a local slope and white noise.

**Held-out workload** · Public test windows drawn independently from the same process.

Each fit uses 384 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| layout | `flat` | `shared-phase` |
| output | `direct` | `seasonal-residual` |
| width | `32` | `8`, `linear` |

Run `python -m benchmark.autoresearch show search.temporal.demand-cycle` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | layout=flat · output=direct · width=32 | 932 | 0.196719 | Yes |
| 2 | layout=shared-phase · output=seasonal-residual · width=linear | 4 | 0.277521 | No |
| 3 | layout=flat · output=seasonal-residual · width=32 | 932 | 0.199467 | Yes |
| 4 | layout=shared-phase · output=direct · width=32 | 161 | 0.271813 | No |
| 5 | layout=shared-phase · output=direct · width=linear | 4 | 0.282374 | No |
| **6** ✓ | layout=flat · output=direct · width=linear | 100 | 0.193421 | Yes |
| 7 | layout=flat · output=seasonal-residual · width=linear | 100 | 0.207341 | No |
| 8 | layout=flat · output=direct · width=8 | 236 | 0.209489 | No |

## Held-out result

**Improved** · 512 evaluation examples. Trial 6 and the starter were retrained with the same three new seeds.

| Refit | Starter RMSE ↓ | Selected RMSE ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.195314 | 0.188087 | +0.00722741 |
| 2 | 0.19564 | 0.195953 | -0.000312433 |
| 3 | 0.193552 | 0.19105 | +0.00250152 |
| **Mean** | 0.194835 | 0.191697 | **+0.00313883** |

Model size changed from 932 to 100 elements (89.3% saved). The quality gate passed.

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 12 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test RMSE ↓ |
|---|---|---:|---:|
| Starter | layout=flat · output=direct · width=32 | 932 | 0.194835 |
| Reference | layout=flat · output=direct · width=linear | 100 | 0.191697 |
| Control | Trial 6 | 100 | 0.191697 |

The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../search.py) · [All trials](../../../results/search.jsonl#L16) · [Refits](../../../results/refits.jsonl#L16)

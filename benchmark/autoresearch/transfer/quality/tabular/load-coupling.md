# Which feature interactions predict failures under heavier loads?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Tabular models · quality · `transfer.tabular.load-coupling`

## Experiment

Sixteen normalized measurements describe an industrial inspection. The effect of a load can depend on the sign of another signal. Learn a binary failure score without access to the equipment settings that generated each outcome.

**Objective** · Maximize accuracy.

**Data** · Simulated inspection readings with a noisy binary response to pairwise loads and a linear term.

**Held-out workload** · Several loads vary over a wider operating range.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| interactions | `none` | `products`, `bilinear`, `cross` |
| width | `24` | `12` |

Run `python -m benchmark.autoresearch show transfer.tabular.load-coupling` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Accuracy ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | interactions=none · width=24 | 458 | 0.693359 | Yes |
| 2 | interactions=bilinear · width=12 | 934 | 0.857422 | Yes |
| 3 | interactions=cross · width=12 | 694 | 0.828125 | Yes |
| **4** ✓ | interactions=bilinear · width=24 | 1,354 | 0.864258 | Yes |
| 5 | interactions=products · width=12 | 1,910 | 0.847656 | Yes |
| 6 | interactions=products · width=24 | 3,578 | 0.847656 | Yes |
| 7 | interactions=none · width=12 | 230 | 0.65332 | Yes |
| 8 | interactions=cross · width=24 | 1,114 | 0.850586 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 4 and the starter were retrained with the same three new seeds.

| Refit | Starter Accuracy ↑ | Selected Accuracy ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.761719 | 0.908203 | +0.146484 |
| 2 | 0.755859 | 0.902344 | +0.146484 |
| 3 | 0.726562 | 0.923828 | +0.197266 |
| **Mean** | 0.748047 | 0.911458 | **+0.163411** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 8 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Accuracy ↑ |
|---|---|---:|---:|
| Starter | interactions=none · width=24 | 458 | 0.723958 |
| Reference | interactions=bilinear · width=24 | 1,354 | 0.920573 |
| Control | Trial 4 | 1,354 | 0.920573 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../structured.py) · [All trials](../../../results/search.jsonl#L53) · [Refits](../../../results/refits.jsonl#L53)

# How should a sensor network estimate position when some nodes malfunction?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Set models · quality · `transfer.sets.contaminated`

## Experiment

Estimate a two-dimensional location from seventeen unordered, noisy sensor readings. Some nodes report outliers and their identities are unknown. Choose how to center the readings and combine the remaining evidence.

**Objective** · Minimize RMSE.

**Data** · Simulated sensor clusters with independent Gaussian errors and occasional large outliers.

**Held-out workload** · A larger proportion of nodes malfunction with a shared directional bias.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| anchor | `origin` | `mean`, `median`, `trimmed` |
| weights | `uniform` | `learned` |

Run `python -m benchmark.autoresearch show transfer.sets.contaminated` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | RMSE ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | anchor=origin · weights=uniform | 82 | 0.160617 | Yes |
| 2 | anchor=mean · weights=learned | 115 | 0.0910583 | Yes |
| 3 | anchor=median · weights=learned | 115 | 0.0589091 | Yes |
| 4 | anchor=median · weights=uniform | 82 | 0.05892 | Yes |
| **5** ✓ | anchor=trimmed · weights=uniform | 82 | 0.0529102 | Yes |
| 6 | anchor=mean · weights=uniform | 82 | 0.142701 | Yes |
| 7 | anchor=origin · weights=learned | 115 | 0.122029 | Yes |
| 8 | anchor=trimmed · weights=learned | 115 | 0.0533088 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 5 and the starter were retrained with the same three new seeds.

| Refit | Starter RMSE ↓ | Selected RMSE ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.590506 | 0.284495 | +0.306012 |
| 2 | 0.650447 | 0.286853 | +0.363594 |
| 3 | 0.588466 | 0.287974 | +0.300491 |
| **Mean** | 0.609806 | 0.286441 | **+0.323366** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 8 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test RMSE ↓ |
|---|---|---:|---:|
| Starter | anchor=origin · weights=uniform | 82 | 0.554475 |
| Reference | anchor=trimmed · weights=uniform | 82 | 0.279535 |
| Control | Trial 5 | 82 | 0.279535 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../structured.py) · [All trials](../../../results/search.jsonl#L35) · [Refits](../../../results/refits.jsonl#L35)

# Which instrument leads when two noisy signals track the same process?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Time series · quality · `transfer.temporal.lead-lag`

## Experiment

Two synchronized channels record 24 samples each. One channel responds a few samples later than the other. Predict the leading channel without seeing the lag or a clean reference trace.

**Objective** · Maximize accuracy.

**Data** · Simulated paired channels observing a common random process with one to three steps of delay.

**Held-out workload** · Sensor gains and channel offsets vary more widely at deployment.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| comparison | `flat` | `convolution`, `correlation`, `contrast` |
| scale | `raw` | `per-channel` |

Run `python -m benchmark.autoresearch show transfer.temporal.lead-lag` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Accuracy ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | comparison=flat · scale=raw | 818 | 0.762695 | Yes |
| 2 | comparison=contrast · scale=raw | 130 | 0.988281 | Yes |
| 3 | comparison=contrast · scale=per-channel | 130 | 0.982422 | Yes |
| 4 | comparison=flat · scale=per-channel | 818 | 0.779297 | Yes |
| **5** ✓ | comparison=correlation · scale=raw | 210 | 0.991211 | Yes |
| 6 | comparison=convolution · scale=raw | 514 | 0.976562 | Yes |
| 7 | comparison=correlation · scale=per-channel | 210 | 0.986328 | Yes |
| 8 | comparison=convolution · scale=per-channel | 514 | 0.980469 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 5 and the starter were retrained with the same three new seeds.

| Refit | Starter Accuracy ↑ | Selected Accuracy ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.664062 | 0.931641 | +0.267578 |
| 2 | 0.634766 | 0.912109 | +0.277344 |
| 3 | 0.703125 | 0.939453 | +0.236328 |
| **Mean** | 0.667318 | 0.927734 | **+0.260417** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 8 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Accuracy ↑ |
|---|---|---:|---:|
| Starter | comparison=flat · scale=raw | 818 | 0.675781 |
| Reference | comparison=correlation · scale=raw | 210 | 0.928385 |
| Control | Trial 5 | 210 | 0.928385 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../structured.py) · [All trials](../../../results/search.jsonl#L57) · [Refits](../../../results/refits.jsonl#L57)

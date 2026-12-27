# Estimating residual energy

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Time series · `discovery.temporal.energy-decay`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Given 24 observations of two real channels in time order, estimate one scalar as (batch, 1). Estimate accumulated energy from channel one when older samples gradually lose influence.

**Data** · Synthetic two-channel sampled traces with noisy scalar response.

**Evaluation** · Longer-range drift increases on test. Measurement noise remains fixed.

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Position-dependent weights on squared amplitudes can learn the decay envelope.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(48, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x):
        z = x.square().flatten(1)
        return self.head(z)


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 2,401 | 0.396216 · 0.374516 | 0.385366 | 0.398609 · 0.433462 · 0.43631 | 0.422794 |
| **Reference** ✓ | 1,601 | 0.0635138 · 0.0626005 | 0.0630571 | 0.0539607 · 0.0719926 · 0.0750933 | 0.0670155 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.322309 on validation and +0.355778 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.331832, +0.379724]. The required gains were 0.00385366 and 0.00422794, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.439792 and the selection averaged 0.070405. Signed gain was +0.369387 with a 95% paired interval of [+0.31441, +0.424364]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.temporal.energy-decay .grove/energy-decay-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L89) · [Held-out scores](../../../results/research-refits.jsonl#L89) · [Replication](../../../results/research-replication.jsonl#L89) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

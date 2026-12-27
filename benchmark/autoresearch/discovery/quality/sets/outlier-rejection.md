# Robust central tendency

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Set models · `discovery.sets.outlier-rejection`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each unordered row contains two coordinates, a measured value and a confidence logit. Estimate one scalar per bag as a (batch, 1) tensor. The number of rows per bag can vary at inference. Preserve permutation invariance. Estimate a typical measurement while limiting the influence of extreme sensor reports.

**Data** · Simulated arrays of independent sensor reports with Gaussian measurement noise.

**Evaluation** · The number of active sensors increases from 10 to 16 on test.

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Learn a position-dependent filter on order statistics. Adaptive pooling handles varying bag sizes.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(20, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x):
        ordered = x.sort(1).values.transpose(1, 2)
        z = torch.nn.functional.adaptive_avg_pool1d(ordered, 5).flatten(1)
        return self.head(z)


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 1,249 | 0.202159 · 0.194138 | 0.198148 | 0.175522 · 0.171997 · 0.180802 | 0.176107 |
| **Reference** ✓ | 705 | 0.0709454 · 0.0802696 | 0.0756075 | 0.0863003 · 0.0937654 · 0.0891653 | 0.0897437 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.122541 on validation and +0.0863631 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.0686135, +0.104113]. The required gains were 0.00198148 and 0.00176107, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.171334 and the selection averaged 0.088518. Signed gain was +0.0828156 with a 95% paired interval of [+0.050837, +0.114794]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.sets.outlier-rejection .grove/outlier-rejection-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L69) · [Held-out scores](../../../results/research-refits.jsonl#L69) · [Replication](../../../results/research-replication.jsonl#L69) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

# Confidence-aware sensor fusion

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Set models · `discovery.sets.consensus`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each unordered row contains two coordinates, a measured value and a confidence logit. Estimate one scalar per bag as a (batch, 1) tensor. The number of rows per bag can vary at inference. Preserve permutation invariance. Predict an array consensus when sensor reliability varies by observation.

**Data** · Simulated arrays of independent sensor reports with Gaussian measurement noise.

**Evaluation** · The number of active sensors increases from 10 to 16 on test.

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Normalize learned reliability scores across sensors to gate their value contributions.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(4, 16), nn.Linear(16, 1))
        self.read = nn.Sequential(nn.Linear(4, 16), nn.Linear(16, 1))

    def forward(self, x):
        return ((3 * self.gate(x)).softmax(1) * self.read(x)).sum(1)


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 1,249 | 0.414308 · 0.397548 | 0.405928 | 0.419442 · 0.39763 · 0.369247 | 0.39544 |
| **Reference** ✓ | 194 | 0.159615 · 0.0399807 | 0.0997978 | 0.0425522 · 0.0446916 · 0.0556325 | 0.0476254 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.30613 on validation and +0.347814 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.268452, +0.427177]. The required gains were 0.00405928 and 0.0039544, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.384007 and the selection averaged 0.186342. Signed gain was +0.197665 with a 95% paired interval of [-0.460906, +0.856235]. **Confirmed**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.sets.consensus .grove/consensus-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L65) · [Held-out scores](../../../results/research-refits.jsonl#L65) · [Replication](../../../results/research-replication.jsonl#L65) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

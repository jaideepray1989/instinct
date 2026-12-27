# Excursion of a distributed signal

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Set models · `discovery.sets.range`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each unordered row contains two coordinates, a measured value and a confidence logit. Estimate one scalar per bag as a (batch, 1) tensor. The number of rows per bag can vary at inference. Preserve permutation invariance. Predict the span of observed values for each array.

**Data** · Simulated arrays of independent sensor reports with Gaussian measurement noise.

**Evaluation** · The number of active sensors increases from 10 to 16 on test.

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Pool both extremes per input channel to retain unusually low and high reports simultaneously.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x):
        z = torch.cat([x.amin(1), x.amax(1)], 1)
        return self.head(z)


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 1,249 | 0.550107 · 0.564771 | 0.557439 | 0.724711 · 0.696341 · 0.674484 | 0.698512 |
| **Reference** ✓ | 321 | 0.0841591 · 0.058176 | 0.0711676 | 0.0523407 · 0.0476095 · 0.143517 | 0.0811556 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.486271 on validation and +0.617356 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.429201, +0.805512]. The required gains were 0.00557439 and 0.00698512, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.683842 and the selection averaged 0.0732688. Signed gain was +0.610574 with a 95% paired interval of [+0.465966, +0.755182]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.sets.range .grove/range-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L71) · [Held-out scores](../../../results/research-refits.jsonl#L71) · [Replication](../../../results/research-replication.jsonl#L71) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

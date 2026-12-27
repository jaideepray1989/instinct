# Confidence-aware sensor fusion

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Set models · `discovery.sets.consensus`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each unordered row contains two coordinates, a measured value and a confidence logit. Estimate one scalar per bag as a (batch, 1) tensor. The number of rows per bag can vary at inference. Preserve permutation invariance. Predict an array consensus when sensor reliability varies by observation.

**Data** · Simulated arrays of independent sensor reports with Gaussian measurement noise.

**Evaluation** · The number of active sensors increases from 10 to 16 on test.

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · Attention heads learn how strongly confidence should affect a reading. Some can saturate when multiple sensors are reliable. A shared linear readout combines the estimates without depending on bag size.

The independent design won the validation comparison. Mean RMSE ↓ on the three selection seeds was 0.0359499.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn
from torch.nn import functional as F


class ConfidencePool(nn.Module):
    def __init__(self):
        super().__init__()
        self.slope = nn.Parameter(torch.linspace(0.1, 2.5, 12))
        self.gate = nn.Linear(1, 12)
        nn.init.uniform_(self.gate.weight, 0.1, 3.0)
        self.fuse = nn.Linear(24, 1, bias=False)
        nn.init.constant_(self.fuse.weight, 1.0 / 24)

    def forward(self, x):
        values, confidence = x[..., 2:3], x[..., 3:4]
        # Some heads can saturate on high-confidence reports.
        scores = torch.cat((confidence * self.slope, F.logsigmoid(self.gate(confidence))), -1)
        estimates = (values * scores.softmax(dim=1)).sum(dim=1)
        return self.fuse(estimates)


def build(task):
    return ConfidencePool()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.0359377 | 0.0368136 | 0.0373886 | 0.00 | — |
| Independent | 0.0350456 | 0.037158 | 0.0371689 | -0.93 | No |
| Expanded | 0.0350456 | 0.037158 | 0.0371689 | -0.93 | No |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L15) · [Proposals](../../proposals.jsonl#L15) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L15) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L15)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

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

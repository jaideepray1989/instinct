# Consensus in densely sampled regions

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Set models · `discovery.sets.locality`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each unordered row contains two coordinates, a measured value and a confidence logit. Estimate one scalar per bag as a (batch, 1) tensor. The number of rows per bag can vary at inference. Preserve permutation invariance. Estimate average signal near clusters of sensors. Isolated reports are less representative.

**Data** · Simulated arrays of independent sensor reports with Gaussian measurement noise.

**Evaluation** · The number of active sensors increases from 10 to 16 on test.

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · Learned radial filters count neighbors at several spatial scales. Attention can retain or suppress isolated readings by changing how much support each sensor needs. The final mixture is invariant to rotations, translations and row order.

The independent design won the validation comparison. Mean RMSE ↓ on the three selection seeds was 0.035159.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class NeighborhoodPool(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_radius = nn.Parameter(torch.linspace(-2.5, 0.7, 12))
        self.sharpness = nn.Parameter(torch.ones(12))
        self.readout = nn.Linear(24, 1, bias=False)
        nn.init.constant_(self.readout.weight, 1.0 / 24)

    def forward(self, x):
        positions, readings = x[..., :2], x[..., 2:3]
        delta = positions.unsqueeze(2) - positions.unsqueeze(1)
        distance_sq = delta.square().sum(dim=-1, keepdim=True)
        radial = torch.exp(-distance_sq * torch.exp(-2 * self.log_radius))
        # Leave out the report itself when estimating local support.
        others = 1 - torch.eye(x.size(1), device=x.device, dtype=x.dtype)
        count = (radial * others[..., None]).sum(dim=2)
        features = torch.cat((count.log1p(), (count + 1e-4).log()), dim=-1)
        weights = (features * self.sharpness.repeat(2)).softmax(dim=1)
        return self.readout((weights * readings).sum(dim=1))


def build(task):
    return NeighborhoodPool()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.0349227 | 0.0375697 | 0.0366721 | 0.00 | — |
| Independent | 0.0374344 | 0.0384065 | 0.0398698 | -8.02 | No |
| Expanded | 0.0374344 | 0.0384065 | 0.0398698 | -8.02 | No |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L18) · [Proposals](../../proposals.jsonl#L18) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L18) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L18)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

Learn pairwise spatial affinities and pool node signals according to the neighborhood support they receive.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.kernel = nn.Sequential(nn.Linear(2, 12), nn.GELU(), nn.Linear(12, 1))
        self.read = nn.Sequential(nn.Linear(4, 16), nn.Linear(16, 1))

    def forward(self, x):
        p = x[:, :, :2]
        w = self.kernel((p[:, :, None] - p[:, None]).abs()).squeeze(3)
        mask = torch.eye(x.shape[1], device=x.device, dtype=torch.bool)
        w = w.masked_fill(mask, -torch.inf).flatten(1).softmax(1).reshape_as(w)
        return (w.sum(2, keepdim=True) * self.read(x)).sum(1)


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 1,249 | 0.174987 · 0.175887 | 0.175437 | 0.124052 · 0.12844 · 0.130324 | 0.127605 |
| **Reference** ✓ | 146 | 0.0560182 · 0.0478808 | 0.0519495 | 0.0400373 · 0.045475 · 0.0402825 | 0.0419316 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.123487 on validation and +0.0856738 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.0761869, +0.0951607]. The required gains were 0.00175437 and 0.00127605, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.133776 and the selection averaged 0.0455311. Signed gain was +0.0882445 with a 95% paired interval of [+0.0820465, +0.0944424]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.sets.locality .grove/locality-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L68) · [Held-out scores](../../../results/research-refits.jsonl#L68) · [Replication](../../../results/research-replication.jsonl#L68) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

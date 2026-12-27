# Spatial trend estimation

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Set models · `discovery.sets.gradient`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each unordered row contains two coordinates, a measured value and a confidence logit. Estimate one scalar per bag as a (batch, 1) tensor. The number of rows per bag can vary at inference. Preserve permutation invariance. Estimate the strength and sign of horizontal association with the measurement.

**Data** · Simulated arrays of independent sensor reports with Gaussian measurement noise.

**Evaluation** · The number of active sensors increases from 10 to 16 on test.

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · Bilinear pooling captures signed associations while separating changes within an array from shifts in its center. A small network uses the observed scales to calibrate each component. Reversing the horizontal axis reverses the prediction.

The independent design won the validation comparison. Mean RMSE ↓ on the three selection seeds was 0.0347546.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class SpatialInteraction(nn.Module):
    def __init__(self):
        super().__init__()
        self.gains = nn.Sequential(
            nn.Linear(2, 24),
            nn.SiLU(),
            nn.Linear(24, 2),
        )

    def forward(self, x):
        horizontal, signal = x[..., 0], x[..., 2]
        center = torch.stack((horizontal, signal), dim=-1)
        means = center.mean(dim=1, keepdim=True)
        offsets = center - means
        # Separate within-array interactions from shifts of the whole array.
        local = (offsets[..., 0] * offsets[..., 1]).mean(dim=1)
        global_term = means[:, 0, 0] * means[:, 0, 1]
        scales = (offsets.square().mean(dim=1) + 1e-6).sqrt()
        interactions = torch.stack((local, global_term), dim=1)
        return (self.gains(scales.log()) * interactions).sum(dim=1, keepdim=True)


def build(task):
    return SpatialInteraction()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.0351934 | 0.0362301 | 0.0346063 | 0.00 | — |
| Independent | 0.0347867 | 0.0353315 | 0.0341431 | +1.34 | No |
| Expanded | 0.0347867 | 0.0353315 | 0.0341431 | +1.34 | No |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L17) · [Proposals](../../proposals.jsonl#L17) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L17) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L17)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

Pool centered feature interactions to isolate spatial covariance from offsets.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x):
        h = x - x.mean(1, keepdim=True)
        z = (h.transpose(1, 2) @ h / x.shape[1]).flatten(1)
        return self.head(z)


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 1,249 | 0.108021 · 0.118496 | 0.113259 | 0.0880532 · 0.0823038 · 0.0905123 | 0.0869564 |
| **Reference** ✓ | 577 | 0.0395784 · 0.0429074 | 0.0412429 | 0.0400774 · 0.0401007 · 0.0451686 | 0.0417822 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.0720158 on validation and +0.0451742 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.0379948, +0.0523536]. The required gains were 0.00113259 and 0.000869564, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.0914998 and the selection averaged 0.0386111. Signed gain was +0.0528887 with a 95% paired interval of [+0.0343076, +0.0714697]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.sets.gradient .grove/gradient-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L67) · [Held-out scores](../../../results/research-refits.jsonl#L67) · [Replication](../../../results/research-replication.jsonl#L67) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

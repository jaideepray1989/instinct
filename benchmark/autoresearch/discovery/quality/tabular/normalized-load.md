# Scale-adjusted resource demand

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Tabular models · `discovery.tabular.normalized-load`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each input has 16 continuous measurements grouped into four consecutive panels of four. Return a (batch, 1) prediction. Predict demand when one panel measures utilization and a second measures available capacity.

**Data** · Synthetic standardized process features with independent additive outcome noise.

**Evaluation** · Held-out feature magnitudes increase by 20%.

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · The model preserves panel identity while pooling over sensors. A gating network sees signed levels, magnitudes and smooth inverse scales so the contribution of any panel can change with the capacity measured by another. The network learns which panels play each role.

The independent design won the validation comparison. Mean RMSE ↓ on the three selection seeds was 0.0660213.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class PanelGates(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(24, 32),
            nn.SiLU(),
            nn.Linear(32, 12),
        )
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        panels = x.reshape(-1, 4, 4)
        level = panels.mean(dim=-1)
        magnitude = panels.abs().mean(dim=-1)
        rms = (panels.square().mean(dim=-1) + 1e-6).sqrt()
        features = torch.cat((level, magnitude, rms), dim=-1)
        # Smooth reciprocal features give the gates sensitivity to small capacities.
        inverse_scale = (0.5 + features.abs()).reciprocal()
        weights = self.gate(torch.cat((features, inverse_scale), dim=-1))
        return (features * weights).sum(dim=-1, keepdim=True) + self.bias


def build(task):
    return PanelGates()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.0660336 | 0.0868801 | 0.0809824 | 0.00 | — |
| Independent | 0.0666103 | 0.0833496 | 0.0887717 | -8.77 | No |
| Expanded | 0.0486461 | 0.0559559 | 0.0577286 | +28.71 | Yes |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L30) · [Proposals](../../proposals.jsonl#L30) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L30) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L30)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

Per-panel magnitude summaries suppress coordinate orientation before nonlinear calibration.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x):
        z = torch.linalg.vector_norm(x.reshape(-1, 4, 4), dim=2)
        return self.head(z)


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 865 | 0.207893 · 0.208585 | 0.208239 | 0.25746 · 0.257108 · 0.259667 | 0.258078 |
| **Reference** ✓ | 193 | 0.0774273 · 0.0841759 | 0.0808016 | 0.0973571 · 0.101734 · 0.112479 | 0.103857 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.127438 on validation and +0.154222 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.13799, +0.170453]. The required gains were 0.00208239 and 0.00258078, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.262101 and the selection averaged 0.0981868. Signed gain was +0.163914 with a 95% paired interval of [+0.118806, +0.209021]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.tabular.normalized-load .grove/normalized-load-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L80) · [Held-out scores](../../../results/research-refits.jsonl#L80) · [Replication](../../../results/research-replication.jsonl#L80) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

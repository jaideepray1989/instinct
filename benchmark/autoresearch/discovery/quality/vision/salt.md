# Removing impulse corruption

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Computer vision · `discovery.vision.salt`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Use channel-first 8 by 8 grayscale input and predict a flattened 64-pixel target in row-major order. Reconstruct the original scan after approximately one in five pixels is replaced by a random extreme value.

**Data** · UCI Optical Recognition of Handwritten Digits (Alpaydin and Kaynak, https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) via sklearn.datasets.load_digits, partitioned by vision._digit_splits before transformation.

**Evaluation** · Disjoint source scans in every split. Test inputs have additional sensor noise (standard deviation 0.04).

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · Only extreme readings are candidates for impulse replacement. The network sees local contrast and the positions of both extrema to distinguish genuine ink and background from isolated impulses. The residual only changes candidate pixels.

The independent design won the validation comparison. Mean RMSE ↓ on the three selection seeds was 0.134637.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn
from torch.nn import functional as F


class ImpulseRepair(nn.Module):
    def __init__(self):
        super().__init__()
        self.repair = nn.Sequential(
            nn.Conv2d(5, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 24, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(24, 1, 3, padding=1),
        )

    def forward(self, x):
        low = (x == x.amin((-2, -1), keepdim=True)).to(x.dtype)
        high = (x == x.amax((-2, -1), keepdim=True)).to(x.dtype)
        contrast = x - F.avg_pool2d(x, 3, stride=1, padding=1)
        features = torch.cat((x, low, high, contrast, contrast.abs()), dim=1)
        residual = self.repair(features)
        return (x + torch.maximum(low, high) * residual).flatten(1)


def build(task):
    return ImpulseRepair()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.133834 | 0.292516 | 0.286885 | 0.00 | — |
| Independent | 0.144585 | 0.232804 | 0.232741 | +18.87 | No |
| Expanded | 0.136621 | 200.07 | 107.681 | -100.00 | Severe regression |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L49) · [Proposals](../../proposals.jsonl#L49) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L49) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L49)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

Combine a convolutional detector for isolated impulses with a global reconstruction path for stroke shape.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 1, 1))
        self.global_path = nn.Sequential(nn.Flatten(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 64))

    def forward(self, x):
        return self.net(x).flatten(1) + self.global_path(x)


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 399 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 6,256 | 0.19431 · 0.19521 | 0.19476 | 0.188945 · 0.194955 · 0.187677 | 0.190526 |
| **Reference** ✓ | 10,817 | 0.174927 · 0.176316 | 0.175622 | 0.169525 · 0.169639 · 0.168713 | 0.169292 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.0191382 on validation and +0.0212331 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.0124311, +0.0300352]. The required gains were 0.0019476 and 0.00190526, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 399 examples. The starter averaged 0.19322 and the selection averaged 0.174176. Signed gain was +0.0190437 with a 95% paired interval of [+0.0119115, +0.0261759]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.vision.salt .grove/salt-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L99) · [Held-out scores](../../../results/research-refits.jsonl#L99) · [Replication](../../../results/research-replication.jsonl#L99) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

# Recovering fine detail from block averages

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Computer vision · `discovery.vision.upsample`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Use channel-first 8 by 8 grayscale input and predict a flattened 64-pixel target in row-major order. Each two-by-two block was replaced by its mean. Predict the original full-resolution scan.

**Data** · UCI Optical Recognition of Handwritten Digits (Alpaydin and Kaynak, https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) via sklearn.datasets.load_digits, partitioned by vision._digit_splits before transformation.

**Evaluation** · Disjoint source scans in every split. Test inputs have additional sensor noise (standard deviation 0.04).

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · Convolutions predict four subpixel corrections per coarse cell and a dense branch supplies position-specific information from the whole image. Centering those corrections preserves each observed average exactly up to floating-point precision.

The independent design won the validation comparison. Mean RMSE ↓ on the three selection seeds was 0.152026.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn
from torch.nn import functional as F


class SubpixelDetail(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(1, 40, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(40, 40, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(40, 4, 3, padding=1),
        )
        self.global_detail = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16, 96),
            nn.GELU(),
            nn.Linear(96, 64),
        )

    def forward(self, x):
        coarse = F.avg_pool2d(x, 2)
        detail = self.spatial(coarse)
        detail = detail + self.global_detail(coarse).reshape_as(detail)
        # The four corrections within a block must preserve its observed mean.
        detail = detail - detail.mean(dim=1, keepdim=True)
        return (x + F.pixel_shuffle(detail, 2)).flatten(1)


def build(task):
    return SubpixelDetail()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.151813 | 0.157118 | 0.157515 | 0.00 | — |
| Independent | 0.147798 | 0.158299 | 0.160548 | -1.89 | No |
| Expanded | 0.147798 | 0.158299 | 0.160548 | -1.89 | No |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L50) · [Proposals](../../proposals.jsonl#L50) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L50) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L50)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

Add four subpixel features per coarse location to a global shape estimate.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.AvgPool2d(2), nn.Conv2d(1, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 4, 3, padding=1), nn.PixelShuffle(2))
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
| Starter | 6,256 | 0.180315 · 0.177368 | 0.178842 | 0.173174 · 0.174215 · 0.181216 | 0.176202 |
| **Reference** ✓ | 9,796 | 0.156682 · 0.159519 | 0.158101 | 0.160488 · 0.160647 · 0.159166 | 0.1601 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.020741 on validation and +0.0161013 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.00325597, +0.0289467]. The required gains were 0.00178842 and 0.00176202, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 399 examples. The starter averaged 0.178032 and the selection averaged 0.160264. Signed gain was +0.0177678 with a 95% paired interval of [+0.0115627, +0.0239729]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.vision.upsample .grove/upsample-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L100) · [Held-out scores](../../../results/research-refits.jsonl#L100) · [Replication](../../../results/research-replication.jsonl#L100) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

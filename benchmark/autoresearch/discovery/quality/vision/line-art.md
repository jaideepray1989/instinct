# Tracing the boundary of ink strokes

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Computer vision · `discovery.vision.line-art`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Use channel-first 8 by 8 grayscale input and predict a flattened 64-pixel target in row-major order. Estimate the binary inner outline of the digit. Interior pixels and background are both negative.

**Data** · UCI Optical Recognition of Handwritten Digits (Alpaydin and Kaynak, https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) via sklearn.datasets.load_digits, partitioned by vision._digit_splits before transformation.

**Evaluation** · Disjoint source scans in every split. Test inputs have additional sensor noise (standard deviation 0.04).

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · Directional and square minimum pooling expose the local extent of ink. A shared bank of learned intensity levels encodes both a pixel and its surroundings. A pointwise classifier learns which combinations identify an inner boundary.

The independent design won the validation comparison. Mean RMSE ↓ on the three selection seeds was 0.0799461.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn
from torch.nn import functional as F


class OutlineNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.levels = nn.Parameter(torch.linspace(0, 1, 12))
        self.log_slope = nn.Parameter(torch.full((12,), 3.5))
        self.classify = nn.Sequential(
            nn.Conv2d(48, 24, 1),
            nn.SiLU(),
            nn.Conv2d(24, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # Directional extrema describe how far a stroke extends around a pixel.
        negative = F.pad(-x, (1, 1, 1, 1))
        horizontal = -F.max_pool2d(negative[:, :, 1:-1, :], (1, 3), stride=1)
        vertical = -F.max_pool2d(negative[:, :, :, 1:-1], (3, 1), stride=1)
        square = -F.max_pool2d(negative, 3, stride=1)
        neighborhoods = torch.cat((x, horizontal, vertical, square), dim=1)
        distance = neighborhoods.unsqueeze(-1) - self.levels
        codes = torch.sigmoid(distance * self.log_slope.exp())
        channels = codes.movedim(-1, 2).flatten(1, 2)
        return self.classify(channels).flatten(1)


def build(task):
    return OutlineNet()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.0720636 | 0.112443 | 0.115813 | 0.00 | — |
| Independent | 0.0515712 | 0.101362 | 0.101951 | +9.86 | Yes |
| Expanded | 0.0515712 | 0.101362 | 0.101951 | +9.86 | Yes |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L46) · [Proposals](../../proposals.jsonl#L46) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L46) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L46)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

A small segmentation head with a sigmoid output bounds predictions while learning local edge patterns.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1, 24, 3, padding=1), nn.GELU(), nn.Conv2d(24, 1, 1), nn.Sigmoid())

    def forward(self, x):
        return (self.net(x)).flatten(1)


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 399 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 6,256 | 0.273754 · 0.274506 | 0.27413 | 0.268924 · 0.268843 · 0.267266 | 0.268344 |
| **Reference** ✓ | 265 | 0.237877 · 0.257266 | 0.247572 | 0.23075 · 0.231789 · 0.256787 | 0.239775 |

**Confirmed** · The locked model's signed gain over the starter was +0.0265581 on validation and +0.0285691 on test. It won 3 of 3 pairs. The 95% paired interval is [-0.010373, +0.0675111]. The required gains were 0.0027413 and 0.00268344, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 399 examples. The starter averaged 0.273999 and the selection averaged 0.24411. Signed gain was +0.0298896 with a 95% paired interval of [+0.0135826, +0.0461967]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.vision.line-art .grove/line-art-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L96) · [Held-out scores](../../../results/research-refits.jsonl#L96) · [Replication](../../../results/research-replication.jsonl#L96) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

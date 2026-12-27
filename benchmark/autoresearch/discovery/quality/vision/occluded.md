# Spatial completion using a validity map

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Computer vision · `discovery.vision.occluded`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Use channel-first 8 by 8 grayscale input and predict a flattened 64-pixel target in row-major order. A square region is missing. Channels contain the masked image and a visibility indicator. Restore the complete scan.

**Data** · UCI Optical Recognition of Handwritten Digits (Alpaydin and Kaynak, https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) via sklearn.datasets.load_digits, partitioned by vision._digit_splits before transformation.

**Evaluation** · Disjoint source scans in every split. Test inputs have additional sensor noise (standard deviation 0.04).

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · Visibility-weighted pooling gives a local starting estimate for the gap. A dense branch supplies information from the entire image and a convolutional decoder learns to continue nearby strokes into the gap. The output copies visible pixels.

The independent design won the validation comparison. Mean RMSE ↓ on the three selection seeds was 0.102313.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn
from torch.nn import functional as F


class MaskedCompletion(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
        )
        self.inpaint = nn.Sequential(
            nn.Conv2d(4, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 24, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(24, 1, 3, padding=1),
        )

    def forward(self, x):
        visible = x[:, 1:2]
        observed = x[:, :1] * visible
        support = F.avg_pool2d(visible, 5, stride=1, padding=2)
        total = F.avg_pool2d(observed, 5, stride=1, padding=2)
        local = total / support.clamp_min(1e-5)
        inputs = torch.cat((observed, visible), dim=1)
        global_map = self.context(inputs).reshape_as(observed)
        features = torch.cat((inputs, local, global_map), dim=1)
        fill = local + self.inpaint(features)
        return (observed + (1 - visible) * fill).flatten(1)


def build(task):
    return MaskedCompletion()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.100352 | 0.647964 | 0.403342 | 0.00 | — |
| Independent | 0.0965664 | 0.105254 | 0.104053 | +74.20 | Yes |
| Expanded | 0.0965664 | 0.105254 | 0.104053 | +74.20 | Yes |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L48) · [Proposals](../../proposals.jsonl#L48) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L48) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L48)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

Combine local and dilated kernels to bridge gaps, then gate the reconstruction with observed visibility.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(2, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 16, 3, dilation=2, padding=2), nn.GELU(), nn.Conv2d(16, 1, 1))

    def forward(self, x):
        return (x[:, :1] + (1 - x[:, 1:]) * self.net(x)).flatten(1)


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 399 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 9,328 | 0.183951 · 0.181815 | 0.182883 | 0.173236 · 0.1792 · 0.181894 | 0.17811 |
| **Reference** ✓ | 2,641 | 0.112704 · 0.112209 | 0.112456 | 0.117837 · 0.116026 · 0.117876 | 0.117246 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.0704269 on validation and +0.0608638 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.0490612, +0.0726664]. The required gains were 0.00182883 and 0.0017811, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 399 examples. The starter averaged 0.187345 and the selection averaged 0.121324. Signed gain was +0.0660209 with a 95% paired interval of [+0.0576439, +0.074398]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.vision.occluded .grove/occluded-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L98) · [Held-out scores](../../../results/research-refits.jsonl#L98) · [Replication](../../../results/research-replication.jsonl#L98) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

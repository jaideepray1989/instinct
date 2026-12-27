# Stabilizing variable illumination

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Computer vision · `discovery.vision.contrast`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Use channel-first 8 by 8 grayscale input and predict a flattened 64-pixel target in row-major order. Recover original intensities from scans with unknown per-image offset and gain.

**Data** · UCI Optical Recognition of Handwritten Digits (Alpaydin and Kaynak, https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) via sklearn.datasets.load_digits, partitioned by vision._digit_splits before transformation.

**Evaluation** · Disjoint source scans in every split. Test inputs have additional sensor noise (standard deviation 0.04).

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · Per-image range and variance normalization provide two views that are stable under gain and offset changes. The residual network also sees the original intensities and nearby pixels so it can correct the initial stretch where useful.

The independent design won the validation comparison. Mean RMSE ↓ on the three selection seeds was 0.00590588.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class ToneCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        self.refine = nn.Sequential(
            nn.Conv2d(3, 16, 1),
            nn.SiLU(),
            nn.Conv2d(16, 20, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(20, 1, 1),
        )

    def forward(self, x):
        dims = (-2, -1)
        low, high = x.amin(dims, keepdim=True), x.amax(dims, keepdim=True)
        stretched = (x - low) / (high - low).clamp_min(1e-5)
        deviation = x - x.mean(dims, keepdim=True)
        contrast = (deviation.square().mean(dims, keepdim=True) + 1e-5).sqrt()
        features = torch.cat((x, stretched, deviation / contrast), dim=1)
        return (stretched + self.refine(features)).flatten(1)


def build(task):
    return ToneCorrection()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.00719773 | 0.097091 | 0.0967564 | 0.00 | — |
| Independent | 0.0387486 | 0.0685306 | 0.0690773 | +28.61 | No |
| Expanded | 0.00628498 | 0.0963851 | 0.096161 | +0.62 | No |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L43) · [Proposals](../../proposals.jsonl#L43) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L43) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L43)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

Instance normalization removes image-wide exposure variation before local intensity calibration.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.InstanceNorm2d(1), nn.Conv2d(1, 16, 1), nn.GELU(), nn.Conv2d(16, 1, 1))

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
| Starter | 6,256 | 0.173675 · 0.175174 | 0.174425 | 0.170854 · 0.174831 · 0.17927 | 0.174985 |
| **Reference** ✓ | 49 | 0.0393886 · 0.0419667 | 0.0406776 | 0.0744906 · 0.0730565 · 0.0839362 | 0.0771611 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.133747 on validation and +0.0978242 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.0892291, +0.106419]. The required gains were 0.00174425 and 0.00174985, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 399 examples. The starter averaged 0.174531 and the selection averaged 0.0727342. Signed gain was +0.101796 with a 95% paired interval of [+0.0936384, +0.109954]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.vision.contrast .grove/contrast-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L93) · [Held-out scores](../../../results/research-refits.jsonl#L93) · [Replication](../../../results/research-replication.jsonl#L93) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

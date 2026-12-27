# Fusing noisy exposures

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Computer vision · `discovery.vision.multiple-exposure`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Use channel-first 8 by 8 grayscale input and predict a flattened 64-pixel target in row-major order. Recover one clean image from three aligned channels with different noise levels.

**Data** · UCI Optical Recognition of Handwritten Digits (Alpaydin and Kaynak, https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) via sklearn.datasets.load_digits, partitioned by vision._digit_splits before transformation.

**Evaluation** · Disjoint source scans in every split. Test inputs have additional sensor noise (standard deviation 0.04).

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · A learned channel mixture accounts for differing exposure quality and starts from an equal average. A residual convolutional network sees the fused image and each exposure’s disagreement with it, so local detail can inform denoising.

The independent design won the validation comparison. Mean RMSE ↓ on the three selection seeds was 0.121659.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class ExposureFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(1, 3, 1, 1))
        self.denoise = nn.Sequential(
            nn.Conv2d(4, 20, 1),
            nn.GELU(),
            nn.Conv2d(20, 24, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(24, 1, 1),
        )

    def forward(self, x):
        weights = (8 * self.logits).softmax(dim=1)
        fused = (weights * x).sum(dim=1, keepdim=True)
        features = torch.cat((fused, x - fused), dim=1)
        return (fused + self.denoise(features)).flatten(1)


def build(task):
    return ExposureFusion()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.117404 | 0.122954 | 0.124201 | 0.00 | — |
| Independent | 0.109263 | 0.113033 | 0.112834 | +8.07 | Yes |
| Expanded | 0.113858 | 0.115954 | 0.113573 | +5.69 | Yes |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L47) · [Proposals](../../proposals.jsonl#L47) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L47) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L47)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

A pointwise mixer can weight the scans before spatial denoising.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 8, 1), nn.Conv2d(8, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 1, 3, padding=1))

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
| Starter | 12,400 | 0.155249 · 0.153416 | 0.154333 | 0.154352 · 0.157256 · 0.155857 | 0.155822 |
| **Reference** ✓ | 1,345 | 0.131123 · 0.130124 | 0.130624 | 0.132202 · 0.131937 · 0.130684 | 0.131608 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.0237088 on validation and +0.0242139 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.0197697, +0.0286582]. The required gains were 0.00154333 and 0.00155822, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 399 examples. The starter averaged 0.15592 and the selection averaged 0.130612. Signed gain was +0.025308 with a 95% paired interval of [+0.0201879, +0.0304281]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.vision.multiple-exposure .grove/multiple-exposure-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L97) · [Held-out scores](../../../results/research-refits.jsonl#L97) · [Replication](../../../results/research-replication.jsonl#L97) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

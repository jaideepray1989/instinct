# Tracing the boundary of ink strokes

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Computer vision · `discovery.vision.line-art`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Use channel-first 8 by 8 grayscale input and predict a flattened 64-pixel target in row-major order. Estimate the binary inner outline of the digit. Interior pixels and background are both negative.

**Data** · UCI Optical Recognition of Handwritten Digits (Alpaydin and Kaynak, https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) via sklearn.datasets.load_digits, partitioned by vision._digit_splits before transformation.

**Evaluation** · Disjoint source scans in every split. Test inputs have additional sensor noise (standard deviation 0.04).

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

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

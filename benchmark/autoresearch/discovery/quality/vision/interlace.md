# Reconstructing interlaced scans

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Computer vision · `discovery.vision.interlace`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Use channel-first 8 by 8 grayscale input and predict a flattened 64-pixel target in row-major order. Only even-numbered rows (starting with row zero) were read. Restore the entire scan.

**Data** · UCI Optical Recognition of Handwritten Digits (Alpaydin and Kaynak, https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) via sklearn.datasets.load_digits, partitioned by vision._digit_splits before transformation.

**Evaluation** · Disjoint source scans in every split. Test inputs have additional sensor noise (standard deviation 0.04).

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Supplement a global projection with anisotropic kernels to interpolate vertically across retained lines.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1, 16, (5, 1), padding=(2, 0)), nn.ReLU(), nn.Conv2d(16, 1, 3, padding=1))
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
| Starter | 6,256 | 0.172677 · 0.169791 | 0.171234 | 0.166357 · 0.177433 · 0.165548 | 0.169779 |
| **Reference** ✓ | 8,561 | 0.125373 · 0.129504 | 0.127438 | 0.126935 · 0.13005 · 0.127076 | 0.12802 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.0437959 on validation and +0.0417592 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.0296029, +0.0539155]. The required gains were 0.00171234 and 0.00169779, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 399 examples. The starter averaged 0.166715 and the selection averaged 0.128804. Signed gain was +0.0379112 with a 95% paired interval of [+0.0295105, +0.046312]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.vision.interlace .grove/interlace-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L95) · [Held-out scores](../../../results/research-refits.jsonl#L95) · [Replication](../../../results/research-replication.jsonl#L95) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

# Scale-adjusted resource demand

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Tabular models · `discovery.tabular.normalized-load`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each input has 16 continuous measurements grouped into four consecutive panels of four. Return a (batch, 1) prediction. Predict demand when one panel measures utilization and a second measures available capacity.

**Data** · Synthetic standardized process features with independent additive outcome noise.

**Evaluation** · Held-out feature magnitudes increase by 20%.

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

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

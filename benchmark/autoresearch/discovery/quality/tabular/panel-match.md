# Coupled panels with opposing effects

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Tabular models · `discovery.tabular.panel-match`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each input has 16 continuous measurements grouped into four consecutive panels of four. Return a (batch, 1) prediction. Predict a net response driven by alignment between pairs of panels.

**Data** · Synthetic standardized process features with independent additive outcome noise.

**Evaluation** · Held-out feature magnitudes increase by 20%.

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

A bilinear path exposes interactions between corresponding coordinates with a small linear readout.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x):
        z = (x.reshape(-1, 2, 2, 4).prod(2)).flatten(1)
        return self.head(z)


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 865 | 0.674239 · 0.639641 | 0.65694 | 0.91626 · 0.99243 · 0.918829 | 0.942507 |
| **Reference** ✓ | 321 | 0.071418 · 0.0802398 | 0.0758289 | 0.119361 · 0.117384 · 0.122334 | 0.119693 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.581111 on validation and +0.822814 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.710444, +0.935183]. The required gains were 0.0065694 and 0.00942507, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.919519 and the selection averaged 0.113034. Signed gain was +0.806485 with a 95% paired interval of [+0.790671, +0.822298]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.tabular.panel-match .grove/panel-match-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L81) · [Held-out scores](../../../results/research-refits.jsonl#L81) · [Replication](../../../results/research-replication.jsonl#L81) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

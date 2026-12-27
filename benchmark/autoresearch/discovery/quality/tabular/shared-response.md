# Calibrating repeated sensing elements

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Tabular models · `discovery.tabular.shared-response`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each input has 16 continuous measurements grouped into four consecutive panels of four. Return a (batch, 1) prediction. Corresponding locations on each panel describe one sensing element. Combine the responses of all four elements.

**Data** · Synthetic standardized process features with independent additive outcome noise.

**Evaluation** · Held-out feature magnitudes increase by 20%.

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Tie a nonlinear calibration network across locations to share evidence about the response curve.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(4, 48), nn.Tanh(), nn.Linear(48, 1))

    def forward(self, x):
        return self.local(x.reshape(-1, 4, 4).transpose(1, 2)).sum(1)


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 865 | 0.37854 · 0.37489 | 0.376715 | 0.463523 · 0.447682 · 0.432596 | 0.447934 |
| **Reference** ✓ | 289 | 0.339292 · 0.275878 | 0.307585 | 0.365425 · 0.369222 · 0.341485 | 0.358711 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.06913 on validation and +0.0892231 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.0644952, +0.113951]. The required gains were 0.00376715 and 0.00447934, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.468933 and the selection averaged 0.382218. Signed gain was +0.086715 with a 95% paired interval of [-0.00929841, +0.182728]. **Confirmed**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.tabular.shared-response .grove/shared-response-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L85) · [Held-out scores](../../../results/research-refits.jsonl#L85) · [Replication](../../../results/research-replication.jsonl#L85) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

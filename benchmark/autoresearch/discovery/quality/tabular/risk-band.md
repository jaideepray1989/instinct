# Exposure inside a narrow band

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Tabular models · `discovery.tabular.risk-band`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each input has 16 continuous measurements grouped into four consecutive panels of four. Return a (batch, 1) prediction. Estimate the average number of measurements per panel inside a hazardous intermediate range.

**Data** · Synthetic standardized process features with independent additive outcome noise.

**Evaluation** · Held-out feature magnitudes increase by 20%.

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Threshold embeddings can approximate a band-pass response through learned combinations of soft steps.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(13, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x):
        offsets = torch.linspace(-3, 3, 13, device=x.device)
        z = torch.sigmoid(12 * (x.unsqueeze(2) - offsets)).sum(1)
        return self.head(z)


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 865 | 0.401995 · 0.401421 | 0.401708 | 0.46462 · 0.455703 · 0.468339 | 0.462887 |
| **Reference** ✓ | 481 | 0.216199 · 0.152787 | 0.184493 | 0.139089 · 0.216204 · 0.138291 | 0.164528 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.217215 on validation and +0.298359 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.171607, +0.425112]. The required gains were 0.00401708 and 0.00462887, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.463138 and the selection averaged 0.196416. Signed gain was +0.266722 with a 95% paired interval of [+0.116868, +0.416577]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.tabular.risk-band .grove/risk-band-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L84) · [Held-out scores](../../../results/research-refits.jsonl#L84) · [Replication](../../../results/research-replication.jsonl#L84) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

# Lagged propagation between channels

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Time series · `discovery.temporal.delayed-response`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Given 24 observations of two real channels in time order, estimate one scalar as (batch, 1). Estimate whether changes in the second signal track earlier values of the first.

**Data** · Synthetic two-channel sampled traces with noisy scalar response.

**Evaluation** · Longer-range drift increases on test. Measurement noise remains fixed.

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

A bank of lagged products exposes candidate transmission delays for a linear readout.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.out = nn.Linear(8, 1, bias=False)

    def forward(self, x):
        corr = [(x[:, :-i, 0] * x[:, i:, 1]).mean(1) for i in range(1, 9)]
        return self.out(torch.stack(corr, 1))


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 2,401 | 0.206607 · 0.220338 | 0.213472 | 0.246769 · 0.243053 · 0.24314 | 0.244321 |
| **Reference** ✓ | 8 | 0.134434 · 0.114686 | 0.12456 | 0.215289 · 0.191896 · 0.26859 | 0.225258 |

**Confirmed** · The locked model's signed gain over the starter was +0.0889121 on validation and +0.0190624 on test. It won 2 of 3 pairs. The 95% paired interval is [-0.079768, +0.117893]. The required gains were 0.00213472 and 0.00244321, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.234437 and the selection averaged 0.188021. Signed gain was +0.0464164 with a 95% paired interval of [-0.143171, +0.236004]. **Confirmed**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.temporal.delayed-response .grove/delayed-response-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L88) · [Held-out scores](../../../results/research-refits.jsonl#L88) · [Replication](../../../results/research-replication.jsonl#L88) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

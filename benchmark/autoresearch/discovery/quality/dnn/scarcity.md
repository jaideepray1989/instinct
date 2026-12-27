# Ranking options with rare strengths

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Neural ranking and ads · `discovery.dnn.scarcity`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Score 16 alternatives per query. Each row has four query coordinates followed by four item coordinates. Return one logit per row in input order. A leading attribute matters most when the rest of the slate lacks a comparable option. Overall quality still matters.

**Data** · Simulated choice sets with Gaussian features and additive utility noise.

**Evaluation** · Feature scales increase by 30% in held-out slates.

**Objective** · NDCG@10 ↑. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Compare each feature to the slate maximum and summarize the best relative position alongside raw attributes.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(5, 24), nn.GELU(), nn.Linear(24, 1))

    def forward(self, x):
        q, a = x.chunk(2, 2)
        gap = a - a.amax(1, keepdim=True)
        z = torch.cat([gap.amax(2, keepdim=True), a], 2)
        return self.head(z).squeeze(2)


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **NDCG@10 ↑**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 321 | 0.76418 · 0.762858 | 0.763519 | 0.811748 · 0.813104 · 0.803052 | 0.809301 |
| **Reference** ✓ | 169 | 0.790946 · 0.794097 | 0.792522 | 0.8476 · 0.842302 · 0.840803 | 0.843568 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.0290027 on validation and +0.0342671 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.0231102, +0.0454241]. The required gains were 0.002 and 0.002, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.805516 and the selection averaged 0.841686. Signed gain was +0.0361704 with a 95% paired interval of [+0.0137199, +0.0586209]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.dnn.scarcity .grove/scarcity-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L54) · [Held-out scores](../../../results/research-refits.jsonl#L54) · [Replication](../../../results/research-replication.jsonl#L54) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

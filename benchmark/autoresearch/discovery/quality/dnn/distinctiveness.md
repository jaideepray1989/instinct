# Standing out in a crowded slate

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Neural ranking and ads · `discovery.dnn.distinctiveness`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Score 16 alternatives per query. Each row has four query coordinates followed by four item coordinates. Return one logit per row in input order. An atypical option may win even if none of its attributes is unusual across the catalog.

**Data** · Simulated choice sets with Gaussian features and additive utility noise.

**Evaluation** · Feature scales increase by 30% in held-out slates.

**Objective** · NDCG@10 ↑. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · A pooled context supplies the local origin. Squared deviations retain magnitude.

The reference design won the validation comparison. Mean NDCG@10 ↑ on the three selection seeds was 0.935856.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(4, 24), nn.GELU(), nn.Linear(24, 1))

    def forward(self, x):
        q, a = x.chunk(2, 2)
        z = (a - a.mean(1, keepdim=True)).square()
        return self.head(z).squeeze(2)


def build(task):
    return Model()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.933677 | 0.96051 | 0.955293 | 0.00 | — |
| Independent | 0.935597 | 0.95773 | 0.952732 | -6.58 | No |
| Expanded | 0.935597 | 0.95773 | 0.952732 | -6.58 | No |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L3) · [Proposals](../../proposals.jsonl#L3) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L3) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L3)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

A pooled context supplies the local origin. Squared deviations retain magnitude.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(4, 24), nn.GELU(), nn.Linear(24, 1))

    def forward(self, x):
        q, a = x.chunk(2, 2)
        z = (a - a.mean(1, keepdim=True)).square()
        return self.head(z).squeeze(2)


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **NDCG@10 ↑**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 321 | 0.818879 · 0.836215 | 0.827547 | 0.828728 · 0.808398 · 0.837629 | 0.824918 |
| **Reference** ✓ | 145 | 0.934468 · 0.932886 | 0.933677 | 0.955117 · 0.954637 · 0.952601 | 0.954118 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.10613 on validation and +0.1292 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.0898964, +0.168504]. The required gains were 0.002 and 0.002, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.835093 and the selection averaged 0.95706. Signed gain was +0.121967 with a 95% paired interval of [+0.0949563, +0.148978]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.dnn.distinctiveness .grove/distinctiveness-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L53) · [Held-out scores](../../../results/research-refits.jsonl#L53) · [Replication](../../../results/research-replication.jsonl#L53) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

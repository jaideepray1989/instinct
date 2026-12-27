# Matching latent preferences

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Neural ranking and ads · `discovery.dnn.compatibility`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Score 16 alternatives per query. Each row has four query coordinates followed by four item coordinates. Return one logit per row in input order. Preferences are signed and vary by query. A high attribute can help one user and hurt another.

**Data** · Simulated choice sets with Gaussian features and additive utility noise.

**Evaluation** · Feature scales increase by 30% in held-out slates.

**Objective** · NDCG@10 ↑. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · A feature cross allows different users to reverse the ordering along each axis.

The reference design won the validation comparison. Mean NDCG@10 ↑ on the three selection seeds was 0.973518.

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
        z = q * a
        return self.head(z).squeeze(2)


def build(task):
    return Model()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.972872 | 0.972893 | 0.97637 | 0.00 | — |
| Independent | 0.974383 | 0.981714 | 0.983186 | +28.84 | No |
| Expanded | 0.975275 | 0.974675 | 0.980633 | +6.57 | No |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L2) · [Proposals](../../proposals.jsonl#L2) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L2) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L2)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

A feature cross allows different users to reverse the ordering along each axis.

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
        z = q * a
        return self.head(z).squeeze(2)


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **NDCG@10 ↑**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 321 | 0.848382 · 0.879669 | 0.864026 | 0.910062 · 0.88597 · 0.883119 | 0.89305 |
| **Reference** ✓ | 145 | 0.972717 · 0.973027 | 0.972872 | 0.974779 · 0.963034 · 0.979755 | 0.972522 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.108846 on validation and +0.0794721 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.0394895, +0.119455]. The required gains were 0.002 and 0.002, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.900059 and the selection averaged 0.966155. Signed gain was +0.0660966 with a 95% paired interval of [+0.00776258, +0.124431]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.dnn.compatibility .grove/compatibility-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L52) · [Held-out scores](../../../results/research-refits.jsonl#L52) · [Replication](../../../results/research-replication.jsonl#L52) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

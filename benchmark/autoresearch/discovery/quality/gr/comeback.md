# Retrieving older choices within a category

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Generative retrieval · `discovery.gr.comeback`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Rank the next item from 12 chronological events. Each contains a group one-hot, slot one-hot (8 each), dwell, satisfaction, exposure and price. Return normalized joint log probabilities in group-major order for 8 groups and 8 slots per group. The latest browse event signals a change of focus. Predict which earlier item the user will reconsider.

**Data** · Synthetic two-token catalog sessions with noisy behavioral signals.

**Evaluation** · A larger share of events have high exposure at test time. Five percent of targets are exploratory throughout.

**Objective** · NDCG@10 ↑. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · The last event supplies a reference category and variant. The attention network compares earlier events with that reference while learning how age and engagement affect reconsideration. Repeated visits contribute to the same item probability.

The independent design won the validation comparison. Mean NDCG@10 ↑ on the three selection seeds was 0.87412.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class ContextualRecall(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(9, 48), nn.GELU(),
            nn.Linear(48, 24), nn.GELU(), nn.Linear(24, 1)
        )

    def forward(self, x):
        group, slot, signals = x.split((8, 8, 4), dim=-1)
        t = torch.linspace(-1, 1, x.size(1), device=x.device, dtype=x.dtype)
        t = t.expand_as(x[..., 0])
        same_group = (group * group[:, -1:]).sum(-1)
        same_slot = (slot * slot[:, -1:]).sum(-1)
        context = torch.stack((
            t, (t == 1).to(x.dtype), same_group, same_slot, t * same_group
        ), dim=-1)
        weights = self.attention(torch.cat((signals, context), dim=-1)).softmax(1)
        # Repeated visits to the same pair contribute to a single probability.
        joint = torch.bmm(group.transpose(1, 2), weights * slot)
        return (joint.flatten(1) + 1e-8).log().log_softmax(-1)


def build(task):
    return ContextualRecall()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.876449 | 0.859218 | 0.862166 | 0.00 | — |
| Independent | 0.874585 | 0.860619 | 0.863203 | +0.75 | No |
| Expanded | 0.877462 | 0.861204 | 0.866199 | +1.41 | No |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L8) · [Proposals](../../proposals.jsonl#L8) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L8) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L8)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

A dot-product match with the latest group can modulate the learned utility of older events.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(8, 16, bias=False)
        self.score = nn.Linear(4, 1)

    def forward(self, x):
        g, s, u = x.split((8, 8, 4), dim=2)
        q = self.query(g)
        w = (q[:, :-1] * q[:, -1:]).sum(2, keepdim=True) + 2 * self.score(u[:, :-1])
        g, s = g[:, :-1], s[:, :-1]
        joint = (w.softmax(1) * g).transpose(1, 2) @ s
        p = joint + 0.001
        group = p.sum(2).log().log_softmax(1)
        slot = p.log().log_softmax(2)
        return (group.unsqueeze(2) + slot).flatten(1)


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **NDCG@10 ↑**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 4,952 | 0.120225 · 0.153916 | 0.137071 | 0.139959 · 0.12901 · 0.156305 | 0.141758 |
| **Reference** ✓ | 133 | 0.81417 · 0.795098 | 0.804634 | 0.875313 · 0.874145 · 0.58977 | 0.779743 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.667563 on validation and +0.637985 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.197829, +1.07814]. The required gains were 0.002 and 0.002, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.139493 and the selection averaged 0.850775. Signed gain was +0.711282 with a 95% paired interval of [+0.65188, +0.770685]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.gr.comeback .grove/comeback-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L58) · [Held-out scores](../../../results/research-refits.jsonl#L58) · [Replication](../../../results/research-replication.jsonl#L58) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

# Inferring downstream interest

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Generative retrieval · `discovery.gr.follow-through`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Rank the next item from 12 chronological events. Each contains a group one-hot, slot one-hot (8 each), dwell, satisfaction, exposure and price. Return normalized joint log probabilities in group-major order for 8 groups and 8 slots per group. Engagement can continue into the page following a productive visit. Recover the downstream item.

**Data** · Synthetic two-token catalog sessions with noisy behavioral signals.

**Evaluation** · A larger share of events have high exposure at test time. Five percent of targets are exploratory throughout.

**Objective** · NDCG@10 ↑. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · A causal window aligns the preceding visit with each potential destination. A shared network can learn which engagement signals carry forward and whether staying in the same category matters. Its attention weights are pooled by destination item.

The independent design won the validation comparison. Mean NDCG@10 ↑ on the three selection seeds was 0.860054.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class TransitionReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.transition = nn.Sequential(
            nn.Linear(13, 64), nn.GELU(), nn.Linear(64, 24), nn.GELU(),
            nn.Linear(24, 1)
        )

    def forward(self, x):
        group, slot, signals = x.split((8, 8, 4), dim=-1)
        # Align a causal two-event window with its destination.
        previous = torch.cat((torch.zeros_like(x[:, :1]), x[:, :-1]), dim=1)
        prev_group, _, prev_signals = previous.split((8, 8, 4), dim=-1)
        same_group = (group * prev_group).sum(-1, keepdim=True)
        has_previous = prev_group.sum(-1, keepdim=True)
        time = torch.linspace(-1, 1, x.size(1), device=x.device, dtype=x.dtype)
        features = torch.cat((
            prev_signals, signals, prev_signals[..., :2] * signals[..., :2],
            same_group, has_previous, time.view(1, -1, 1).expand_as(same_group)
        ), dim=-1)
        attention = self.transition(features).softmax(1)
        joint = torch.bmm(group.transpose(1, 2), attention * slot)
        return (joint.flatten(1) + 1e-8).log().log_softmax(-1)


def build(task):
    return TransitionReader()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.856193 | 0.870244 | 0.856914 | 0.00 | — |
| Independent | 0.861242 | 0.869495 | 0.860665 | -0.57 | No |
| Expanded | 0.862463 | 0.870915 | 0.859781 | +0.52 | No |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L10) · [Proposals](../../proposals.jsonl#L10) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L10) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L10)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

A causal two-event convolution can associate preceding engagement with the current ID.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(4, 16, 2), nn.GELU(), nn.Conv1d(16, 1, 1))

    def forward(self, x):
        g, s, u = x.split((8, 8, 4), dim=2)
        w = self.conv(torch.nn.functional.pad(u.transpose(1, 2), (1, 0))).transpose(1, 2)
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
| Starter | 4,952 | 0.125324 · 0.087127 | 0.106226 | 0.11051 · 0.117764 · 0.096885 | 0.108386 |
| **Reference** ✓ | 161 | 0.860046 · 0.852454 | 0.85625 | 0.853362 · 0.855732 · 0.857005 | 0.855366 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.750025 on validation and +0.74698 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.718068, +0.775892]. The required gains were 0.002 and 0.002, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.112237 and the selection averaged 0.873833. Signed gain was +0.761596 with a 95% paired interval of [+0.751375, +0.771816]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.gr.follow-through .grove/follow-through-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L60) · [Held-out scores](../../../results/research-refits.jsonl#L60) · [Replication](../../../results/research-replication.jsonl#L60) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

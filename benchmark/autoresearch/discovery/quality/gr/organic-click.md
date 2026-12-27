# Correcting exposure in repeat consumption

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Generative retrieval · `discovery.gr.organic-click`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Rank the next item from 12 chronological events. Each contains a group one-hot, slot one-hot (8 each), dwell, satisfaction, exposure and price. Return normalized joint log probabilities in group-major order for 8 groups and 8 slots per group. High placement can increase observed dwell while organic interest better predicts a return.

**Data** · Synthetic two-token catalog sessions with noisy behavioral signals.

**Evaluation** · A larger share of events have high exposure at test time. Five percent of targets are exploratory throughout.

**Objective** · NDCG@10 ↑. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · A direct linear path lets the model adjust observed dwell for exposure. A nonlinear path captures interactions with satisfaction, price and recency. The resulting attention is pooled over visits to each item.

The independent design won the validation comparison. Mean NDCG@10 ↑ on the three selection seeds was 0.886891.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class ExposureReader(nn.Module):
    def __init__(self):
        super().__init__()
        # Preserve a direct linear path for exposure adjustment.
        self.adjustment = nn.Sequential(
            nn.Linear(2, 24, bias=False), nn.Linear(24, 1, bias=False)
        )
        self.context = nn.Sequential(
            nn.Linear(5, 48), nn.GELU(), nn.Linear(48, 1)
        )

    def forward(self, x):
        groups, slots, signals = x.split((8, 8, 4), dim=-1)
        observed = torch.stack((signals[..., 0], signals[..., 2]), dim=-1)
        time = torch.linspace(-1, 1, x.size(1), device=x.device, dtype=x.dtype)
        position = time.view(1, -1, 1).expand_as(signals[..., :1])
        features = torch.cat((signals, position), dim=-1)
        score = self.adjustment(observed) + self.context(features)
        items = torch.bmm(groups.transpose(1, 2), slots * score.softmax(1))
        return (items.flatten(1) + 1e-8).log().log_softmax(-1)


def build(task):
    return ExposureReader()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.885286 | 0.896438 | 0.893584 | 0.00 | — |
| Independent | 0.882249 | 0.887606 | 0.889058 | -7.86 | No |
| Expanded | 0.882249 | 0.887606 | 0.889058 | -7.86 | No |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L12) · [Proposals](../../proposals.jsonl#L12) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L12) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L12)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

A shared linear utility model can discount exposure before aggregating repeated group-slot pairs.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Linear(4, 1, bias=False)

    def forward(self, x):
        g, s, u = x.split((8, 8, 4), dim=2)
        w = 3 * self.score(u)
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
| Starter | 4,952 | 0.130176 · 0.141942 | 0.136059 | 0.130839 · 0.111167 · 0.143186 | 0.128398 |
| **Reference** ✓ | 4 | 0.839036 · 0.814493 | 0.826765 | 0.809178 · 0.888236 · 0.895637 | 0.86435 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.690706 on validation and +0.735953 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.608291, +0.863615]. The required gains were 0.002 and 0.002, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.135137 and the selection averaged 0.803789. Signed gain was +0.668652 with a 95% paired interval of [+0.438691, +0.898613]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.gr.organic-click .grove/organic-click-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L62) · [Held-out scores](../../../results/research-refits.jsonl#L62) · [Replication](../../../results/research-replication.jsonl#L62) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

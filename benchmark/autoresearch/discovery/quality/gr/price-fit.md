# Reorders with a preferred price range

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Generative retrieval · `discovery.gr.price-fit`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Rank the next item from 12 chronological events. Each contains a group one-hot, slot one-hot (8 each), dwell, satisfaction, exposure and price. Return normalized joint log probabilities in group-major order for 8 groups and 8 slots per group. The highest dwell item may fall outside the user's price band. Prices are centered on the user's usual basket.

**Data** · Synthetic two-token catalog sessions with noisy behavioral signals.

**Evaluation** · A larger share of events have high exposure at test time. Five percent of targets are exploratory throughout.

**Objective** · NDCG@10 ↑. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · Signed price and two measures of distance from the usual basket allow both symmetric price sensitivity and different effects above and below the center. The event network combines them with engagement before pooling attention by item.

The independent design won the validation comparison. Mean NDCG@10 ↑ on the three selection seeds was 0.888196.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class PriceAwareReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.price = nn.Linear(3, 48, bias=False)
        self.behavior = nn.Linear(4, 48)
        self.attention = nn.Sequential(
            nn.GELU(), nn.Linear(48, 24), nn.GELU(), nn.Linear(24, 1)
        )

    def forward(self, x):
        groups, slots, signals = x.split((8, 8, 4), dim=-1)
        price = signals[..., -1]
        price_features = torch.stack((price, price.abs(), price.square()), -1)
        time = torch.linspace(-1, 1, x.size(1), device=x.device, dtype=x.dtype)
        position = time.view(1, -1, 1).expand_as(signals[..., :1])
        behavior = torch.cat((signals[..., :3], position), dim=-1)
        state = self.price(price_features) + self.behavior(behavior)
        weights = self.attention(state).softmax(1)
        items = torch.bmm(groups.transpose(1, 2), weights * slots)
        return (items.flatten(1) + 1e-8).log().log_softmax(-1)


def build(task):
    return PriceAwareReader()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.885178 | 0.888782 | 0.868043 | 0.00 | — |
| Independent | 0.888077 | 0.891311 | 0.871276 | +2.27 | No |
| Expanded | 0.888077 | 0.891311 | 0.871276 | +2.27 | No |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L13) · [Proposals](../../proposals.jsonl#L13) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L13) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L13)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

A hidden nonlinear scorer can learn two-sided price preferences before copying an item.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x):
        g, s, u = x.split((8, 8, 4), dim=2)
        w = self.score(u)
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
| Starter | 4,952 | 0.123342 · 0.124052 | 0.123697 | 0.0820118 · 0.104815 · 0.14842 | 0.111749 |
| **Reference** ✓ | 193 | 0.799549 · 0.820395 | 0.809972 | 0.808609 · 0.788677 · 0.815981 | 0.804422 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.686275 on validation and +0.692673 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.616935, +0.768411]. The required gains were 0.002 and 0.002, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.121872 and the selection averaged 0.799682. Signed gain was +0.67781 with a 95% paired interval of [+0.619822, +0.735798]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.gr.price-fit .grove/price-fit-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L63) · [Held-out scores](../../../results/research-refits.jsonl#L63) · [Replication](../../../results/research-replication.jsonl#L63) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

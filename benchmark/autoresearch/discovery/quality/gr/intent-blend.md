# Combining complementary intents

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Generative retrieval · `discovery.gr.intent-blend`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Rank the next item from 12 chronological events. Each contains a group one-hot, slot one-hot (8 each), dwell, satisfaction, exposure and price. Return normalized joint log probabilities in group-major order for 8 groups and 8 slots per group. A user may prefer the category of one item and the variant of another. Previously unseen pairs are possible.

**Data** · Synthetic two-token catalog sessions with noisy behavioral signals.

**Evaluation** · A larger share of events have high exposure at test time. Five percent of targets are exploratory throughout.

**Objective** · NDCG@10 ↑. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · Separate attention heads learn which visits reveal category preference and which reveal variant preference. Combining their distributions gives previously unseen pairs support while sharing the event encoder across both predictions.

The independent design won the validation comparison. Mean NDCG@10 ↑ on the three selection seeds was 0.850992.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class DualIntentReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(5, 64), nn.GELU(), nn.Linear(64, 32), nn.GELU(),
            nn.Linear(32, 2)
        )

    def forward(self, x):
        groups, slots, signals = x.split((8, 8, 4), dim=-1)
        time = torch.linspace(-1, 1, x.size(1), device=x.device, dtype=x.dtype)
        position = time.view(1, -1, 1).expand_as(signals[..., :1])
        weights = self.attention(torch.cat((signals, position), dim=-1)).softmax(1)
        # Distinct attention heads can point to different events.
        category = (groups * weights[..., :1]).sum(1)
        variant = (slots * weights[..., 1:]).sum(1)
        group_logp = (category + 1e-8).log().log_softmax(-1)
        slot_logp = (variant + 1e-8).log().log_softmax(-1)
        return (group_logp.unsqueeze(-1) + slot_logp.unsqueeze(1)).flatten(1)


def build(task):
    return DualIntentReader()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.847179 | 0.842899 | 0.828851 | 0.00 | — |
| Independent | 0.849502 | 0.848393 | 0.828917 | +0.04 | No |
| Expanded | 0.849502 | 0.848393 | 0.828917 | +0.04 | No |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L11) · [Proposals](../../proposals.jsonl#L11) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L11) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L11)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

Use separate attention distributions to retrieve categories and variants from different events.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.keys = nn.Sequential(nn.Linear(4, 24), nn.Tanh(), nn.Linear(24, 2))

    def forward(self, x):
        g, s, u = x.split((8, 8, 4), dim=2)
        w = self.keys(u)
        a, b = w.softmax(1).unbind(2)
        joint = (a[:, None] @ g).transpose(1, 2) @ (b[:, None] @ s)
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
| Starter | 4,952 | 0.141747 · 0.139668 | 0.140708 | 0.132888 · 0.107338 · 0.118496 | 0.119574 |
| **Reference** ✓ | 170 | 0.825644 · 0.82231 | 0.823977 | 0.818286 · 0.826751 · 0.816939 | 0.820659 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.683269 on validation and +0.701085 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.658456, +0.743714]. The required gains were 0.002 and 0.002, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.125388 and the selection averaged 0.813321. Signed gain was +0.687933 with a 95% paired interval of [+0.66305, +0.712816]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.gr.intent-blend .grove/intent-blend-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L61) · [Held-out scores](../../../results/research-refits.jsonl#L61) · [Replication](../../../results/research-replication.jsonl#L61) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

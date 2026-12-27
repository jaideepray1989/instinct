# Combining complementary intents

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Generative retrieval · `discovery.gr.intent-blend`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Rank the next item from 12 chronological events. Each contains a group one-hot, slot one-hot (8 each), dwell, satisfaction, exposure and price. Return normalized joint log probabilities in group-major order for 8 groups and 8 slots per group. A user may prefer the category of one item and the variant of another. Previously unseen pairs are possible.

**Data** · Synthetic two-token catalog sessions with noisy behavioral signals.

**Evaluation** · A larger share of events have high exposure at test time. Five percent of targets are exploratory throughout.

**Objective** · NDCG@10 ↑. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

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

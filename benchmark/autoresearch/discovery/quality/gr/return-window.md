# Revisiting items after a session

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Generative retrieval · `discovery.gr.return-window`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Rank the next item from 12 chronological events. Each contains a group one-hot, slot one-hot (8 each), dwell, satisfaction, exposure and price. Return normalized joint log probabilities in group-major order for 8 groups and 8 slots per group. Recent interactions often displace older favorites. Preserve evidence about which items were viewed together with each signal.

**Data** · Synthetic two-token catalog sessions with noisy behavioral signals.

**Evaluation** · A larger share of events have high exposure at test time. Five percent of targets are exploratory throughout.

**Objective** · NDCG@10 ↑. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · A smooth position basis and learned position codes support both gradual recency effects and a sharp return window. Event attention preserves which item was associated with each signal, and pooling sums the evidence from repeat visits.

The independent design won the validation comparison. Mean NDCG@10 ↑ on the three selection seeds was 0.904854.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class TemporalReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.time_code = nn.Parameter(torch.zeros(1, 12, 8))
        self.event = nn.Linear(7, 40)
        self.readout = nn.Sequential(
            nn.Linear(48, 32), nn.GELU(), nn.Linear(32, 1)
        )

    def forward(self, x):
        groups, slots, signals = x.split((8, 8, 4), dim=-1)
        t = torch.linspace(-1, 1, x.size(1), device=x.device, dtype=x.dtype)
        trend = torch.stack((t, t.square(), t.pow(3)), dim=-1)
        features = torch.cat((signals, trend.expand(x.size(0), -1, -1)), dim=-1)
        # Smooth trends share evidence across adjacent positions. The learned
        # code can represent a sharper change near the end of the session.
        state = self.event(features)
        code = self.time_code.expand(x.size(0), -1, -1)
        weights = self.readout(torch.cat((state, code), dim=-1)).softmax(1)
        joint = torch.bmm(groups.transpose(1, 2), weights * slots)
        return (joint.flatten(1) + 1e-8).log().log_softmax(-1)


def build(task):
    return TemporalReader()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.902342 | 0.893692 | 0.889803 | 0.00 | — |
| Independent | 0.902208 | 0.894678 | 0.89117 | +0.93 | No |
| Expanded | 0.902208 | 0.894678 | 0.89117 | +0.93 | No |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L14) · [Proposals](../../proposals.jsonl#L14) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L14) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L14)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

Learn a position bias and a content score for each event, then redistribute mass to observed IDs.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.age = nn.Parameter(torch.zeros(1, 12, 1))
        self.score = nn.Linear(4, 1)

    def forward(self, x):
        g, s, u = x.split((8, 8, 4), dim=2)
        w = self.score(u) + 4 * self.age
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
| Starter | 4,952 | 0.134342 · 0.105112 | 0.119727 | 0.0953744 · 0.101057 · 0.113977 | 0.10347 |
| **Reference** ✓ | 17 | 0.819861 · 0.844716 | 0.832289 | 0.738705 · 0.879756 · 0.816718 | 0.811727 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.712561 on validation and +0.708257 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.539703, +0.876811]. The required gains were 0.002 and 0.002, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.10287 and the selection averaged 0.842895. Signed gain was +0.740025 with a 95% paired interval of [+0.639382, +0.840669]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.gr.return-window .grove/return-window-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L64) · [Held-out scores](../../../results/research-refits.jsonl#L64) · [Replication](../../../results/research-replication.jsonl#L64) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

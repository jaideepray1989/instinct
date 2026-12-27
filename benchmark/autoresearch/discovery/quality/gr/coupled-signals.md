# When engagement changes the meaning of a rating

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Generative retrieval · `discovery.gr.coupled-signals`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Rank the next item from 12 chronological events. Each contains a group one-hot, slot one-hot (8 each), dwell, satisfaction, exposure and price. Return normalized joint log probabilities in group-major order for 8 groups and 8 slots per group. Satisfaction and dwell are standardized relative to the user. A strong deviation in one changes how to interpret the other.

**Data** · Synthetic two-token catalog sessions with noisy behavioral signals.

**Evaluation** · A larger share of events have high exposure at test time. Five percent of targets are exploratory throughout.

**Objective** · NDCG@10 ↑. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · Products and absolute contrasts of the two standardized signals make agreement, disagreement and large deviations visible to a small attention network. Routing the learned event weights to their original item pairs preserves the association between each signal and its item.

The independent design won the validation comparison. Mean NDCG@10 ↑ on the three selection seeds was 0.862647.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class InteractionMemory(nn.Module):
    def __init__(self):
        super().__init__()
        self.readout = nn.Sequential(
            nn.Linear(8, 48), nn.GELU(), nn.Linear(48, 24), nn.GELU(),
            nn.Linear(24, 1)
        )

    def forward(self, x):
        groups, slots, signals = x.split((8, 8, 4), dim=-1)
        dwell, satisfaction = signals[..., 0], signals[..., 1]
        time = torch.linspace(-1, 1, x.size(1), device=x.device, dtype=x.dtype)
        interactions = torch.stack((
            dwell * satisfaction,
            (dwell - satisfaction).abs(),
            (dwell + satisfaction).abs(),
            time.expand_as(dwell),
        ), -1)
        features = torch.cat((signals, interactions), -1)
        attention = self.readout(features).softmax(1)
        items = torch.bmm(groups.transpose(1, 2), slots * attention)
        return (items.flatten(1) + 1e-8).log().log_softmax(-1)


def build(task):
    return InteractionMemory()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.862005 | 0.870001 | 0.853103 | 0.00 | — |
| Independent | 0.863247 | 0.867502 | 0.85372 | -1.89 | No |
| Expanded | 0.863247 | 0.867502 | 0.85372 | -1.89 | No |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L9) · [Proposals](../../proposals.jsonl#L9) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L9) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L9)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

A bilinear scoring layer can condition the direction of one signal on the other before retrieval.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Bilinear(4, 4, 1, bias=False)
        self.skip = nn.Linear(4, 1)

    def forward(self, x):
        g, s, u = x.split((8, 8, 4), dim=2)
        w = self.score(u, u) + self.skip(u)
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
| Starter | 4,952 | 0.105614 · 0.105788 | 0.105701 | 0.119496 · 0.097095 · 0.119358 | 0.111983 |
| **Reference** ✓ | 21 | 0.818177 · 0.787367 | 0.802772 | 0.839237 · 0.749684 · 0.793039 | 0.793986 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.697071 on validation and +0.682003 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.596696, +0.767311]. The required gains were 0.002 and 0.002, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.11342 and the selection averaged 0.794707. Signed gain was +0.681287 with a 95% paired interval of [+0.527341, +0.835233]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.gr.coupled-signals .grove/coupled-signals-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L59) · [Held-out scores](../../../results/research-refits.jsonl#L59) · [Replication](../../../results/research-replication.jsonl#L59) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

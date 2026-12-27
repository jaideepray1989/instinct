# Ranking with multiple requirements

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Neural ranking and ads · `discovery.dnn.veto`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Score 16 alternatives per query. Each row has four query coordinates followed by four item coordinates. Return one logit per row in input order. Each query coordinate expresses a soft requirement. One major shortfall can disqualify an item.

**Data** · Simulated choice sets with Gaussian features and additive utility noise.

**Evaluation** · Feature scales increase by 30% in held-out slates.

**Objective** · NDCG@10 ↑. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · Ordering signed margins gives the same input channel to the weakest requirement for every query. Explicit shortfall features help the network distinguish a severe violation from several small ones and trade them against overall quality.

The independent design won the validation comparison. Mean NDCG@10 ↑ on the three selection seeds was 0.927641.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class RequirementRanker(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(9, 48), nn.GELU(), nn.Linear(48, 24), nn.GELU(),
            nn.Linear(24, 1)
        )

    def forward(self, x):
        query, item = x.chunk(2, dim=-1)
        margins = (item - query).sort(dim=-1).values
        gaps = (-margins).relu()
        summary = torch.stack((
            gaps.amax(-1),
            gaps.sum(-1),
            gaps.norm(dim=-1),
            item.mean(-1),
            (query * item).mean(-1),
        ), -1)
        features = torch.cat((margins, summary), dim=-1)
        return self.score(features).squeeze(-1)


def build(task):
    return RequirementRanker()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.927168 | 0.939552 | 0.946949 | 0.00 | — |
| Independent | 0.931687 | 0.940549 | 0.947212 | +0.50 | No |
| Expanded | 0.931687 | 0.940549 | 0.947212 | +0.50 | No |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L7) · [Proposals](../../proposals.jsonl#L7) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L7) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L7)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

A shared encoder over pairs of query and item attributes can pool the strongest objection to each item.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.pair = nn.Sequential(nn.Linear(2, 24), nn.GELU())
        self.out = nn.Linear(24, 1)

    def forward(self, x):
        q, a = x.chunk(2, 2)
        z = self.pair(torch.stack([q, a], 3))
        return self.out(z.amax(2)).squeeze(2)


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **NDCG@10 ↑**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 321 | 0.785566 · 0.805305 | 0.795435 | 0.776104 · 0.820677 · 0.753925 | 0.783568 |
| **Reference** ✓ | 97 | 0.905266 · 0.894475 | 0.89987 | 0.880112 · 0.864434 · 0.852087 | 0.865544 |

**Confirmed** · The locked model's signed gain over the starter was +0.104435 on validation and +0.0819761 on test. It won 3 of 3 pairs. The 95% paired interval is [-0.00056398, +0.164516]. The required gains were 0.002 and 0.002, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.789813 and the selection averaged 0.839136. Signed gain was +0.0493225 with a 95% paired interval of [+0.0321395, +0.0665056]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.dnn.veto .grove/veto-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L57) · [Held-out scores](../../../results/research-refits.jsonl#L57) · [Replication](../../../results/research-replication.jsonl#L57) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

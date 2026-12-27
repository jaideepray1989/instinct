# Retrieving specialists for multi-interest queries

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Neural ranking and ads · `discovery.dnn.specialist`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Score 16 alternatives per query. Each row has four query coordinates followed by four item coordinates. Return one logit per row in input order. A match with one strong preference can outweigh mediocre agreement elsewhere.

**Data** · Simulated choice sets with Gaussian features and additive utility noise.

**Evaluation** · Feature scales increase by 30% in held-out slates.

**Objective** · NDCG@10 ↑. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · Sorting signed preference matches lets a single shared head learn how much the strongest match and its lead over the next match matter. Total agreement and item quality retain evidence about less prominent attributes.

The independent design won the validation comparison. Mean NDCG@10 ↑ on the three selection seeds was 0.950473.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class SpecialistRanker(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(8, 48), nn.GELU(), nn.Linear(48, 1)
        )

    def forward(self, x):
        query, item = x.chunk(2, dim=-1)
        matches = query * item
        ordered = matches.sort(-1, descending=True).values
        pooled = torch.stack((
            matches.sum(-1),
            ordered[..., 0] - ordered[..., 1],
            (query - item).abs().amin(-1),
            item.mean(-1),
        ), -1)
        return self.score(torch.cat((ordered, pooled), dim=-1)).squeeze(-1)


def build(task):
    return SpecialistRanker()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.949993 | 0.967516 | 0.969935 | 0.00 | — |
| Independent | 0.953798 | 0.965402 | 0.97103 | -6.11 | No |
| Expanded | 0.953798 | 0.965402 | 0.97103 | -6.11 | No |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L5) · [Proposals](../../proposals.jsonl#L5) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L5) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L5)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

Pool axis-specific interactions after a shared nonlinear projection to preserve exceptional matches.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(1, 16), nn.GELU())
        self.out = nn.Linear(16, 1)

    def forward(self, x):
        q, a = x.chunk(2, 2)
        return self.out(self.proj((q * a).unsqueeze(3)).amax(2)).squeeze(2)


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **NDCG@10 ↑**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 321 | 0.777286 · 0.787333 | 0.78231 | 0.788884 · 0.787197 · 0.798753 | 0.791611 |
| **Reference** ✓ | 49 | 0.949888 · 0.946687 | 0.948288 | 0.971181 · 0.974064 · 0.975546 | 0.973597 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.165978 on validation and +0.181986 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.169455, +0.194517]. The required gains were 0.002 and 0.002, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.794705 and the selection averaged 0.966348. Signed gain was +0.171642 with a 95% paired interval of [+0.1692, +0.174085]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.dnn.specialist .grove/specialist-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L55) · [Held-out scores](../../../results/research-refits.jsonl#L55) · [Replication](../../../results/research-replication.jsonl#L55) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

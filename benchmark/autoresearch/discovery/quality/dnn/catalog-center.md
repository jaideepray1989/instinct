# Choosing a representative option

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Neural ranking and ads · `discovery.dnn.catalog-center`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Score 16 alternatives per query. Each row has four query coordinates followed by four item coordinates. Return one logit per row in input order. Predict the item a group picks as representative of the alternatives. Individual query preferences can be irrelevant to group consensus.

**Data** · Simulated choice sets with Gaussian features and additive utility noise.

**Evaluation** · Feature scales increase by 30% in held-out slates.

**Objective** · NDCG@10 ↑. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · A shared network compares each candidate with the slate mean, the coordinate median and the other items. These summaries let it learn whether consensus favors typical attributes or small distances to many neighbors, while ignoring individual query preferences.

The independent design won the validation comparison. Mean NDCG@10 ↑ on the three selection seeds was 0.77644.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class ConsensusRanker(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(7, 48), nn.GELU(), nn.Linear(48, 1)
        )

    def forward(self, x):
        items = x[..., 4:]
        center = items.mean(1, keepdim=True)
        median = items.median(1, keepdim=True).values
        offset = (items - center).abs()
        robust_offset = (items - median).abs()
        distances = torch.cdist(items, items)
        features = torch.stack((
            offset.square().sum(-1),
            offset.sum(-1),
            offset.amax(-1),
            robust_offset.sum(-1),
            distances.mean(-1),
            distances.median(-1).values,
            distances.amax(-1),
        ), -1)
        # Express centrality relative to the typical candidate in this slate.
        return self.score(features - features.mean(1, keepdim=True)).squeeze(-1)


def build(task):
    return ConsensusRanker()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.774222 | 0.812736 | 0.824716 | 0.00 | — |
| Independent | 0.784204 | 0.818675 | 0.824832 | +0.07 | No |
| Expanded | 0.784204 | 0.818675 | 0.824832 | +0.07 | No |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L1) · [Proposals](../../proposals.jsonl#L1) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L1) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L1)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

Average learned comparisons to every other item, allowing an item close to many peers to rank highly.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.pair = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, x):
        a = x[:, :, 4:]
        diff = a[:, :, None] - a[:, None, :]
        return self.pair(diff).mean(2).squeeze(2)


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **NDCG@10 ↑**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 321 | 0.701744 · 0.701236 | 0.70149 | 0.733485 · 0.743656 · 0.722556 | 0.733232 |
| **Reference** ✓ | 97 | 0.761106 · 0.763257 | 0.762182 | 0.76965 · 0.807676 · 0.805612 | 0.794313 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.0606918 on validation and +0.0610808 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.00249709, +0.119664]. The required gains were 0.002 and 0.002, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.741579 and the selection averaged 0.782908. Signed gain was +0.041329 with a 95% paired interval of [+0.00400575, +0.0786523]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.dnn.catalog-center .grove/catalog-center-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L51) · [Held-out scores](../../../results/research-refits.jsonl#L51) · [Replication](../../../results/research-replication.jsonl#L51) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

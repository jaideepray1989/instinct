# Finding substitutes with similar attributes

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Neural ranking and ads · `discovery.dnn.substitutes`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Score 16 alternatives per query. Each row has four query coordinates followed by four item coordinates. Return one logit per row in input order. Users provide preferred levels. Overshooting a preference can be as costly as falling short.

**Data** · Simulated choice sets with Gaussian features and additive utility noise.

**Evaluation** · Feature scales increase by 30% in held-out slates.

**Objective** · NDCG@10 ↑. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · Absolute deviations treat overshooting and falling short symmetrically. A small network combines several distance measures, and a separate linear term can adjust the penalty for each coordinate.

The independent design won the validation comparison. Mean NDCG@10 ↑ on the three selection seeds was 0.952889.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class MetricRanker(nn.Module):
    def __init__(self):
        super().__init__()
        self.metric = nn.Sequential(
            nn.Linear(6, 48), nn.GELU(), nn.Linear(48, 1, bias=False)
        )
        self.axis = nn.Linear(4, 1, bias=False)
        nn.init.zeros_(self.axis.weight)

    def forward(self, x):
        query, item = x.chunk(2, dim=-1)
        delta = (query - item).abs()
        measures = torch.stack((
            delta.sum(-1),
            delta.square().sum(-1),
            delta.norm(dim=-1),
            delta.amax(-1),
            delta.amin(-1),
            item.mean(-1),
        ), -1)
        relative = measures - measures.mean(1, keepdim=True)
        return (self.metric(relative) + self.axis(delta)).squeeze(-1)


def build(task):
    return MetricRanker()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.950712 | 0.967455 | 0.960757 | 0.00 | — |
| Independent | 0.959371 | 0.969139 | 0.970844 | +5.17 | No |
| Expanded | 0.959371 | 0.969139 | 0.970844 | +5.17 | No |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L6) · [Proposals](../../proposals.jsonl#L6) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L6) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L6)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

Represent signed and unsigned differences so the scorer can generalize across target levels.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(8, 24), nn.GELU(), nn.Linear(24, 1))

    def forward(self, x):
        q, a = x.chunk(2, 2)
        z = torch.cat([a - q, (a - q).abs()], 2)
        return self.head(z).squeeze(2)


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **NDCG@10 ↑**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 321 | 0.850009 · 0.867792 | 0.858901 | 0.876917 · 0.870565 · 0.865908 | 0.87113 |
| **Reference** ✓ | 241 | 0.953423 · 0.946403 | 0.949913 | 0.978855 · 0.97498 · 0.975941 | 0.976592 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.0910123 on validation and +0.105462 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.0951582, +0.115765]. The required gains were 0.002 and 0.002, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.863302 and the selection averaged 0.968598. Signed gain was +0.105296 with a 95% paired interval of [+0.08552, +0.125072]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.dnn.substitutes .grove/substitutes-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L56) · [Held-out scores](../../../results/research-refits.jsonl#L56) · [Replication](../../../results/research-replication.jsonl#L56) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

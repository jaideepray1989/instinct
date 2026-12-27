# Intensity across machine cycles

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Time series · `discovery.temporal.cycle-extremes`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Given 24 observations of two real channels in time order, estimate one scalar as (batch, 1). Estimate average peak intensity on channel one over four equal machine cycles.

**Data** · Synthetic two-channel sampled traces with noisy scalar response.

**Evaluation** · Longer-range drift increases on test. Measurement noise remains fixed.

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · Non-overlapping temporal pooling prevents one large cycle from masking the other cycles.

The reference design won the validation comparison. Mean RMSE ↓ on the three selection seeds was 0.0431451.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x):
        z = torch.nn.functional.max_pool1d(x.transpose(1, 2), 6).flatten(1)
        return self.head(z)


def build(task):
    return Model()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.0475788 | 0.0551652 | 0.0647111 | 0.00 | — |
| Independent | 0.0374446 | 0.0391309 | 0.0390514 | +29.07 | Yes |
| Expanded | 0.0374446 | 0.0391309 | 0.0390514 | +29.07 | Yes |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L37) · [Proposals](../../proposals.jsonl#L37) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L37) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L37)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

Non-overlapping temporal pooling prevents one large cycle from masking the other cycles.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x):
        z = torch.nn.functional.max_pool1d(x.transpose(1, 2), 6).flatten(1)
        return self.head(z)


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 2,401 | 0.279507 · 0.27274 | 0.276123 | 0.26987 · 0.268182 · 0.286505 | 0.274853 |
| **Reference** ✓ | 321 | 0.0505265 · 0.0446311 | 0.0475788 | 0.0579984 · 0.0706623 · 0.0528468 | 0.0605025 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.228544 on validation and +0.21435 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.169148, +0.259552]. The required gains were 0.00276123 and 0.00274853, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.292851 and the selection averaged 0.0534868. Signed gain was +0.239364 with a 95% paired interval of [+0.217084, +0.261644]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.temporal.cycle-extremes .grove/cycle-extremes-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L87) · [Held-out scores](../../../results/research-refits.jsonl#L87) · [Replication](../../../results/research-replication.jsonl#L87) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

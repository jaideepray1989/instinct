# Persistence of record values

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Time series · `discovery.temporal.running-record`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Given 24 observations of two real channels in time order, estimate one scalar as (batch, 1). Predict sustained severity when a monitor retains the strongest first-channel observation so far.

**Data** · Synthetic two-channel sampled traces with noisy scalar response.

**Evaluation** · Longer-range drift increases on test. Measurement noise remains fixed.

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · Each detector learns a different combination of level and magnitude. Cumulative max pooling carries its strongest activation forward, so a long-lived record contributes at many time steps. A linear layer learns to combine the pooled features.

The independent design won the validation comparison. Mean RMSE ↓ on the three selection seeds was 0.0413102.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class PersistentFeatures(nn.Module):
    """Track the best activation so far for each learned detector."""

    def __init__(self):
        super().__init__()
        self.detectors = nn.Linear(2, 48, bias=False)
        self.score = nn.Linear(48, 1, bias=False)

    def forward(self, x):
        trace = x[:, :, 0]
        features = self.detectors(torch.stack((trace, trace.abs()), dim=-1))
        memory = torch.cummax(features, dim=1).values
        return self.score(memory.mean(dim=1))


def build(task):
    return PersistentFeatures()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.0387204 | 0.0504904 | 0.0457941 | 0.00 | — |
| Independent | 0.0369873 | 0.0366912 | 0.0398788 | +12.92 | Yes |
| Expanded | 0.0369873 | 0.0366912 | 0.0398788 | +12.92 | Yes |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L41) · [Proposals](../../proposals.jsonl#L41) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L41) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L41)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

A cumulative pooling path retains early peaks through the remaining time steps.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(2, 32)
        self.out = nn.Linear(32, 1)

    def forward(self, x):
        return self.out(self.embed(x).cummax(1).values.mean(1))


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 2,401 | 0.365815 · 0.379812 | 0.372814 | 0.444909 · 0.431803 · 0.42537 | 0.434028 |
| **Reference** ✓ | 129 | 0.083623 · 0.0648925 | 0.0742578 | 0.0523012 · 0.0667519 · 0.0696564 | 0.0629031 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.298556 on validation and +0.371124 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.323474, +0.418775]. The required gains were 0.00372814 and 0.00434028, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.413617 and the selection averaged 0.0756664. Signed gain was +0.33795 with a 95% paired interval of [+0.299136, +0.376765]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.temporal.running-record .grove/running-record-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L91) · [Held-out scores](../../../results/research-refits.jsonl#L91) · [Replication](../../../results/research-replication.jsonl#L91) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

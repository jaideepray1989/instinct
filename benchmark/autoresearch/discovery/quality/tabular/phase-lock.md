# Periodic actuator response

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Tabular models · `discovery.tabular.phase-lock`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each input has 16 continuous measurements grouped into four consecutive panels of four. Return a (batch, 1) prediction. Predict a repeated response as settings on the first panel move through multiple cycles.

**Data** · Synthetic standardized process features with independent additive outcome noise.

**Evaluation** · Held-out feature magnitudes increase by 20%.

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · A periodic feature bank gives the regressor a way to express non-monotonic responses.

The reference design won the validation comparison. Mean RMSE ↓ on the three selection seeds was 0.0478048.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x):
        phase = x[:, :4, None] * torch.arange(1, 5, device=x.device)
        z = torch.cat([phase.sin(), phase.cos()], 2).flatten(1)
        return self.head(z)


def build(task):
    return Model()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.048994 | 0.0737553 | 0.0605642 | 0.00 | — |
| Independent | 0.0513944 | 0.0644398 | 0.0625397 | -3.16 | No |
| Expanded | 0.0588412 | 0.073849 | 0.0700153 | -13.50 | No |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L32) · [Proposals](../../proposals.jsonl#L32) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L32) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L32)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

A periodic feature bank gives the regressor a way to express non-monotonic responses.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x):
        phase = x[:, :4, None] * torch.arange(1, 5, device=x.device)
        z = torch.cat([phase.sin(), phase.cos()], 2).flatten(1)
        return self.head(z)


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 865 | 0.364055 · 0.363812 | 0.363933 | 0.36923 · 0.371893 · 0.371978 | 0.371034 |
| **Reference** ✓ | 1,089 | 0.0494245 · 0.0485635 | 0.048994 | 0.0658141 · 0.0563215 · 0.065259 | 0.0624649 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.314939 on validation and +0.308569 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.292955, +0.324183]. The required gains were 0.00363933 and 0.00371034, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.362687 and the selection averaged 0.0590964. Signed gain was +0.303591 with a 95% paired interval of [+0.288185, +0.318997]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.tabular.phase-lock .grove/phase-lock-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L82) · [Held-out scores](../../../results/research-refits.jsonl#L82) · [Replication](../../../results/research-replication.jsonl#L82) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

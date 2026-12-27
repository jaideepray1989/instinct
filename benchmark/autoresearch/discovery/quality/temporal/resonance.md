# Phase-robust vibration monitoring

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Time series · `discovery.temporal.resonance`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Given 24 observations of two real channels in time order, estimate one scalar as (batch, 1). Predict vibration strength near a six-sample period in the first channel.

**Data** · Synthetic two-channel sampled traces with noisy scalar response.

**Evaluation** · Longer-range drift increases on test. Measurement noise remains fixed.

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · Magnitude spectra expose periodic energy irrespective of phase. A learned readout can select the relevant band.

The reference design won the validation comparison. Mean RMSE ↓ on the three selection seeds was 0.069413.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(26, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x):
        z = torch.fft.rfft(x, dim=1, norm='ortho').abs().flatten(1)
        return self.head(z)


def build(task):
    return Model()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.0566636 | 0.0527871 | 0.056964 | 0.00 | — |
| Independent | 0.043912 | 0.0466216 | 0.0433868 | +11.68 | Yes |
| Expanded | 0.043912 | 0.0466216 | 0.0433868 | +11.68 | Yes |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L40) · [Proposals](../../proposals.jsonl#L40) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L40) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L40)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

Magnitude spectra expose periodic energy irrespective of phase. A learned readout can select the relevant band.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(26, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x):
        z = torch.fft.rfft(x, dim=1, norm='ortho').abs().flatten(1)
        return self.head(z)


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 2,401 | 0.338672 · 0.314767 | 0.326719 | 0.358671 · 0.325503 · 0.336847 | 0.34034 |
| **Reference** ✓ | 897 | 0.0578501 · 0.055477 | 0.0566636 | 0.0482931 · 0.0525547 · 0.0463974 | 0.0490817 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.270056 on validation and +0.291258 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.244735, +0.337782]. The required gains were 0.00326719 and 0.0034034, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.306187 and the selection averaged 0.0750636. Signed gain was +0.231123 with a 95% paired interval of [+0.159425, +0.302821]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.temporal.resonance .grove/resonance-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L90) · [Held-out scores](../../../results/research-refits.jsonl#L90) · [Replication](../../../results/research-replication.jsonl#L90) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

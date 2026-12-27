# Oscillation rate from short traces

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Time series · `discovery.temporal.burst-count`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Given 24 observations of two real channels in time order, estimate one scalar as (batch, 1). Estimate the number of crossings through zero on the first channel per six samples.

**Data** · Synthetic two-channel sampled traces with noisy scalar response.

**Evaluation** · Longer-range drift increases on test. Measurement noise remains fixed.

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · A two-sample convolution learns local patterns in the polarity of the first trace. Absolute activations give identical predictions when the whole trace is inverted. Mean pooling makes the learned response independent of where a pattern occurs.

The independent design won the validation comparison. Mean RMSE ↓ on the three selection seeds was 0.0431893.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class PolarityConv(nn.Module):
    """A bank of two-sample filters with polarity-invariant activations."""

    def __init__(self):
        super().__init__()
        self.filters = nn.Conv1d(1, 64, kernel_size=2, bias=False)
        self.readout = nn.Linear(64, 1, bias=False)

    def forward(self, x):
        polarity = x[:, :, 0].sign().unsqueeze(1)
        activations = self.filters(polarity).abs()
        return self.readout(activations.mean(dim=-1))


def build(task):
    return PolarityConv()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.0396174 | 0.0405035 | 0.0369607 | 0.00 | — |
| Independent | 0.101433 | 0.108215 | 0.126422 | -100.00 | Severe regression |
| Expanded | 0.101433 | 0.108215 | 0.126422 | -100.00 | Severe regression |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L36) · [Proposals](../../proposals.jsonl#L36) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L36) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L36)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

A saturating input nonlinearity reduces sensitivity to amplitude before a learned local detector.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(2, 32, 2), nn.GELU())
        self.out = nn.Linear(32, 1)

    def forward(self, x):
        return self.out(self.conv(torch.tanh(5 * x).transpose(1, 2)).mean(2))


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 2,401 | 0.774349 · 0.767038 | 0.770694 | 0.785019 · 0.832093 · 0.792429 | 0.80318 |
| **Reference** ✓ | 193 | 0.522194 · 0.528204 | 0.525199 | 0.618622 · 0.615205 · 0.609676 | 0.614501 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.245495 on validation and +0.188679 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.124684, +0.252675]. The required gains were 0.00770694 and 0.0080318, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.865196 and the selection averaged 0.629037. Signed gain was +0.236159 with a 95% paired interval of [+0.0801384, +0.39218]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.temporal.burst-count .grove/burst-count-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L86) · [Held-out scores](../../../results/research-refits.jsonl#L86) · [Replication](../../../results/research-replication.jsonl#L86) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

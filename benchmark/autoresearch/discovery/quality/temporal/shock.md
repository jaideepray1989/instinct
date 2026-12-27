# Transient surge detection

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Time series · `discovery.temporal.shock`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Given 24 observations of two real channels in time order, estimate one scalar as (batch, 1). Estimate the strongest upward jump in channel one.

**Data** · Synthetic two-channel sampled traces with noisy scalar response.

**Evaluation** · Longer-range drift increases on test. Measurement noise remains fixed.

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · Centering the trace makes the prediction insensitive to a constant offset. Short convolutional filters learn direction and contrast from neighboring samples. Global max pooling preserves brief transients regardless of their position.

The independent design won the validation comparison. Mean RMSE ↓ on the three selection seeds was 0.0634661.

<details><summary>Incumbent PyTorch model</summary>

```python
from torch import nn


class TransientReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.filters = nn.Conv1d(1, 64, kernel_size=2, bias=False)
        self.readout = nn.Linear(64, 1, bias=False)

    def forward(self, x):
        trace = x[:, :, 0].unsqueeze(1)
        centered = trace - trace.mean(dim=-1, keepdim=True)
        responses = self.filters(centered)
        return self.readout(responses.amax(dim=-1))


def build(task):
    return TransientReader()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.0562936 | 0.0722154 | 0.0636613 | 0.00 | — |
| Independent | 0.0411788 | 0.0409527 | 0.0415273 | +34.77 | Yes |
| Expanded | 0.0411788 | 0.0409527 | 0.0415273 | +34.77 | Yes |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L42) · [Proposals](../../proposals.jsonl#L42) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L42) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L42)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

A two-tap convolution detects edges at arbitrary times before peak pooling.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(2, 24, 2)
        self.out = nn.Linear(24, 1)

    def forward(self, x):
        return self.out(self.conv(x.transpose(1, 2)).amax(2))


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 2,401 | 0.702925 · 0.719467 | 0.711196 | 0.725928 · 0.750605 · 0.775627 | 0.75072 |
| **Reference** ✓ | 145 | 0.182326 · 0.329466 | 0.255896 | 0.344582 · 0.270899 · 0.389074 | 0.334851 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.4553 on validation and +0.415868 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.278381, +0.553355]. The required gains were 0.00711196 and 0.0075072, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.779215 and the selection averaged 0.436196. Signed gain was +0.343019 with a 95% paired interval of [+0.287584, +0.398454]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.temporal.shock .grove/shock-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L92) · [Held-out scores](../../../results/research-refits.jsonl#L92) · [Replication](../../../results/research-replication.jsonl#L92) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

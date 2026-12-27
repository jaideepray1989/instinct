# Peak load across sensors

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Set models · `discovery.sets.peak-load`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each unordered row contains two coordinates, a measured value and a confidence logit. Estimate one scalar per bag as a (batch, 1) tensor. The number of rows per bag can vary at inference. Preserve permutation invariance. Estimate the highest instantaneous load despite noisy readout.

**Data** · Simulated arrays of independent sensor reports with Gaussian measurement noise.

**Evaluation** · The number of active sensors increases from 10 to 16 on test.

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · Max pooling learned scalar projections lets a single exceptional reading survive even in a large bag. Positive and negative projections expose both tails for the final regression layer to calibrate.

The independent design won the validation comparison. Mean RMSE ↓ on the three selection seeds was 0.0363471.

<details><summary>Incumbent PyTorch model</summary>

```python
from torch import nn


class PeakEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.lift = nn.Linear(1, 40, bias=False)
        self.readout = nn.Linear(40, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, x):
        features = self.lift(x[..., 2:3])
        return self.readout(features.amax(dim=1))


def build(task):
    return PeakEncoder()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.0374297 | 0.0373738 | 0.0373822 | 0.00 | — |
| Independent | 0.0373753 | 0.0366635 | 0.0383071 | -2.41 | No |
| Expanded | 0.0362731 | 0.0393392 | 0.038519 | -5.00 | No |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L20) · [Proposals](../../proposals.jsonl#L20) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L20) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L20)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

Max pooling over a learned projection preserves rare large activations.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 32)
        self.out = nn.Linear(32, 1)

    def forward(self, x):
        return self.out(self.proj(x).amax(1))


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 1,249 | 0.407175 · 0.406181 | 0.406678 | 0.491531 · 0.483587 · 0.533482 | 0.502866 |
| **Reference** ✓ | 193 | 0.107109 · 0.100231 | 0.10367 | 0.0932028 · 0.112171 · 0.402055 | 0.202476 |

**Confirmed** · The locked model's signed gain over the starter was +0.303008 on validation and +0.30039 on test. It won 3 of 3 pairs. The 95% paired interval is [-0.0646382, +0.665419]. The required gains were 0.00406678 and 0.00502866, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.506374 and the selection averaged 0.115605. Signed gain was +0.390769 with a 95% paired interval of [+0.315212, +0.466326]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.sets.peak-load .grove/peak-load-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L70) · [Held-out scores](../../../results/research-refits.jsonl#L70) · [Replication](../../../results/research-replication.jsonl#L70) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

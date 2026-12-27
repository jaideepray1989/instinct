# Detecting disagreement

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Set models · `discovery.sets.dispersion`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each unordered row contains two coordinates, a measured value and a confidence logit. Estimate one scalar per bag as a (batch, 1) tensor. The number of rows per bag can vary at inference. Preserve permutation invariance. Predict the spread of measurements around the local array mean.

**Data** · Simulated arrays of independent sensor reports with Gaussian measurement noise.

**Evaluation** · The number of active sensors increases from 10 to 16 on test.

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · Centering removes common offsets. Average magnitude, root mean square and energy give the readout complementary information about scale and large deviations. Bias-free layers keep predictions near zero for nearly constant bags.

The independent design won the validation comparison. Mean RMSE ↓ on the three selection seeds was 0.03764.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class DeviationEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(3, 32, bias=False),
            nn.LeakyReLU(0.2),
            nn.Linear(32, 1, bias=False),
        )

    def forward(self, x):
        readings = x[..., 2:3]
        magnitude = (readings - readings.mean(dim=1, keepdim=True)).abs()
        energy = magnitude.square().mean(dim=1)
        rms = (energy + 1e-8).sqrt()
        # Encode both scale and departures from linear scaling.
        stats = torch.cat((rms, energy - rms, magnitude.mean(dim=1) - rms), dim=1)
        return self.head(stats)


def build(task):
    return DeviationEncoder()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.0389532 | 0.039886 | 0.0399695 | 0.00 | — |
| Independent | 0.0364269 | 0.0336663 | 0.034369 | +14.01 | Yes |
| Expanded | 0.0364269 | 0.0336663 | 0.034369 | +14.01 | Yes |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L16) · [Proposals](../../proposals.jsonl#L16) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L16) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L16)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

Channel-wise moments capture heterogeneity that can disappear from a mean embedding.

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
        z = torch.cat([x.mean(1), x.std(1)], 1)
        return self.head(z)


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 1,249 | 0.160732 · 0.154137 | 0.157435 | 0.131577 · 0.108859 · 0.149804 | 0.13008 |
| **Reference** ✓ | 321 | 0.086288 · 0.0756464 | 0.0809672 | 0.0516376 · 0.125097 · 0.128766 | 0.101833 |

**Confirmed** · The locked model's signed gain over the starter was +0.0764677 on validation and +0.0282465 on test. It won 2 of 3 pairs. The 95% paired interval is [-0.0922148, +0.148708]. The required gains were 0.00157435 and 0.0013008, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.132597 and the selection averaged 0.0998776. Signed gain was +0.0327194 with a 95% paired interval of [-0.0445426, +0.109981]. **Confirmed**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.sets.dispersion .grove/dispersion-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L66) · [Held-out scores](../../../results/research-refits.jsonl#L66) · [Replication](../../../results/research-replication.jsonl#L66) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

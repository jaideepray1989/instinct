# Relative calibration drift

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Tabular models · `discovery.tabular.relative-order`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each input has 16 continuous measurements grouped into four consecutive panels of four. Return a (batch, 1) prediction. Estimate the prevalence of positive deviations between matched sensors on panels one and two.

**Data** · Synthetic standardized process features with independent additive outcome noise.

**Evaluation** · Held-out feature magnitudes increase by 20%.

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · A shared encoder compares matched readings at several learned sensitivities. Broad responses can represent gradual drift and steep ones can distinguish close pairs. Pooling treats the four comparisons equally and a linear layer learns their calibration.

The independent design won the validation comparison. Mean RMSE ↓ on the three selection seeds was 0.0488597.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class PairEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_scale = nn.Parameter(torch.linspace(-1.0, 5.5, 24))
        self.offset = nn.Parameter(torch.zeros(24))
        self.readout = nn.Linear(24, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, x):
        first, second = x[:, :4], x[:, 4:8]
        diff = (first - second).unsqueeze(-1)
        responses = torch.sigmoid(diff * self.log_scale.exp() + self.offset)
        return self.readout(responses.mean(dim=1))


def build(task):
    return PairEncoder()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.049022 | 0.0468145 | 0.0496068 | 0.00 | — |
| Independent | 0.0374902 | 0.0371969 | 0.0381884 | +20.54 | Yes |
| Expanded | 0.0374902 | 0.0371969 | 0.0381884 | +20.54 | Yes |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L33) · [Proposals](../../proposals.jsonl#L33) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L33) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L33)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

Use a shared saturating comparison network over the corresponding readings.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.out = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))

    def forward(self, x):
        return self.out(4 * (x[:, :4] - x[:, 4:8]).unsqueeze(2)).mean(1)


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 865 | 0.163322 · 0.16971 | 0.166516 | 0.195824 · 0.199062 · 0.20378 | 0.199555 |
| **Reference** ✓ | 49 | 0.0710185 · 0.083714 | 0.0773662 | 0.0856759 · 0.0732991 · 0.124539 | 0.0945046 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.0891502 on validation and +0.105051 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.0462352, +0.163866]. The required gains were 0.00166516 and 0.00199555, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.18332 and the selection averaged 0.0668214. Signed gain was +0.116499 with a 95% paired interval of [+0.0957654, +0.137233]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.tabular.relative-order .grove/relative-order-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L83) · [Held-out scores](../../../results/research-refits.jsonl#L83) · [Replication](../../../results/research-replication.jsonl#L83) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

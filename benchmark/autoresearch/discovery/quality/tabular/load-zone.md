# Operating regimes with separate transfer functions

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Tabular models · `discovery.tabular.load-zone`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each input has 16 continuous measurements grouped into four consecutive panels of four. Return a (batch, 1) prediction. The first panel contains mode indicators. Which downstream readings matter depends on operating mode.

**Data** · Synthetic standardized process features with independent additive outcome noise.

**Evaluation** · Held-out feature magnitudes increase by 20%.

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · Route each example to a mixture of affine experts using the control panel as a gate.

The reference design won the validation comparison. Mean RMSE ↓ on the three selection seeds was 0.194801.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(4, 32), nn.Linear(32, 4))
        self.experts = nn.Sequential(nn.Linear(16, 48), nn.Linear(48, 4))

    def forward(self, x):
        return ((4 * self.gate(x[:, :4])).softmax(1) * self.experts(x)).sum(1, keepdim=True)


def build(task):
    return Model()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.193151 | 0.246162 | 0.237405 | 0.00 | — |
| Independent | 0.300157 | 0.340694 | 0.355237 | -33.17 | No |
| Expanded | 0.186904 | 0.220464 | 0.229358 | +3.39 | Yes |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L29) · [Proposals](../../proposals.jsonl#L29) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L29) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L29)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

Route each example to a mixture of affine experts using the control panel as a gate.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(4, 32), nn.Linear(32, 4))
        self.experts = nn.Sequential(nn.Linear(16, 48), nn.Linear(48, 4))

    def forward(self, x):
        return ((4 * self.gate(x[:, :4])).softmax(1) * self.experts(x)).sum(1, keepdim=True)


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 865 | 0.542062 · 0.504475 | 0.523268 | 0.559003 · 0.62372 · 0.575711 | 0.586144 |
| **Reference** ✓ | 1,304 | 0.189167 · 0.197135 | 0.193151 | 0.195627 · 0.196271 · 0.186669 | 0.192856 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.330117 on validation and +0.393289 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.313182, +0.473396]. The required gains were 0.00523268 and 0.00586144, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.602438 and the selection averaged 0.187064. Signed gain was +0.415374 with a 95% paired interval of [+0.346585, +0.484162]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.tabular.load-zone .grove/load-zone-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L79) · [Held-out scores](../../../results/research-refits.jsonl#L79) · [Replication](../../../results/research-replication.jsonl#L79) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

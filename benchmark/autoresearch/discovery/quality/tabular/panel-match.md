# Coupled panels with opposing effects

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Tabular models · `discovery.tabular.panel-match`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each input has 16 continuous measurements grouped into four consecutive panels of four. Return a (batch, 1) prediction. Predict a net response driven by alignment between pairs of panels.

**Data** · Synthetic standardized process features with independent additive outcome noise.

**Evaluation** · Held-out feature magnitudes increase by 20%.

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · The model compares corresponding measurements for all six panel pairs. Each pair starts with equal channel weights and can adjust them independently. A factorized linear readout learns the direction and magnitude of each pair's contribution.

The independent design won the validation comparison. Mean RMSE ↓ on the three selection seeds was 0.0385018.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class PanelInteractionReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("pairs", torch.triu_indices(4, 4, offset=1))
        self.channel_offsets = nn.Parameter(torch.zeros(6, 4))
        self.readout = nn.Sequential(
            nn.Linear(6, 32, bias=False), nn.Linear(32, 1)
        )
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, x):
        panels = x.reshape(-1, 4, 4)
        left, right = self.pairs.unbind(0)
        products = panels[:, left] * panels[:, right]
        # Begin with a common scale for all corresponding measurements.
        alignment = (products * (1 + self.channel_offsets)).sum(-1) / 2
        return self.readout(alignment)


def build(task):
    return PanelInteractionReader()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.0382848 | 0.0381686 | 0.0406342 | 0.00 | — |
| Independent | 0.0424226 | 0.0435973 | 0.0422294 | -12.45 | No |
| Expanded | 0.0424226 | 0.0435973 | 0.0422294 | -12.45 | No |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L31) · [Proposals](../../proposals.jsonl#L31) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L31) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L31)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

A bilinear path exposes interactions between corresponding coordinates with a small linear readout.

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
        z = (x.reshape(-1, 2, 2, 4).prod(2)).flatten(1)
        return self.head(z)


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 865 | 0.674239 · 0.639641 | 0.65694 | 0.91626 · 0.99243 · 0.918829 | 0.942507 |
| **Reference** ✓ | 321 | 0.071418 · 0.0802398 | 0.0758289 | 0.119361 · 0.117384 · 0.122334 | 0.119693 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.581111 on validation and +0.822814 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.710444, +0.935183]. The required gains were 0.0065694 and 0.00942507, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.919519 and the selection averaged 0.113034. Signed gain was +0.806485 with a 95% paired interval of [+0.790671, +0.822298]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.tabular.panel-match .grove/panel-match-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L81) · [Held-out scores](../../../results/research-refits.jsonl#L81) · [Replication](../../../results/research-replication.jsonl#L81) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

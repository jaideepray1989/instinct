# Correcting directional motion blur

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Computer vision · `discovery.vision.horizontal-blur`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Use channel-first 8 by 8 grayscale input and predict a flattened 64-pixel target in row-major order. Recover the original scan from an input with horizontal motion smear and periodic boundary effects.

**Data** · UCI Optical Recognition of Handwritten Digits (Alpaydin and Kaynak, https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) via sklearn.datasets.load_digits, partitioned by vision._digit_splits before transformation.

**Evaluation** · Disjoint source scans in every split. Test inputs have additional sensor noise (standard deviation 0.04).

**Objective** · RMSE ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · A learned Fourier filter shares its response across rows and respects the periodic boundary. Its complex weights allow both phase and amplitude correction. A small spatial network uses adjacent rows to estimate detail that the filter cannot recover on its own.

The independent design won the validation comparison. Mean RMSE ↓ on the three selection seeds was 0.0415174.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class RowFilter(nn.Module):
    def __init__(self):
        super().__init__()
        self.response = nn.Parameter(torch.zeros(2, 5))
        # Let the filter learn larger corrections in attenuated frequency bands.
        self.register_buffer("scale", 2 * torch.arange(1.0, 6.0).square())
        self.refine = nn.Sequential(
            nn.Conv2d(2, 24, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(24, 1, 3, padding=1),
        )

    def forward(self, x):
        spectrum = torch.fft.rfft(x, dim=-1)
        correction = torch.complex(self.response[0], self.response[1]) * self.scale
        filtered = torch.fft.irfft(spectrum * (1 + correction), dim=-1)
        detail = self.refine(torch.cat((x, filtered), dim=1))
        return (filtered + detail).flatten(1)


def build(task):
    return RowFilter()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.0416628 | 0.144326 | 0.145811 | 0.00 | — |
| Independent | 0.0198367 | 0.162855 | 0.161563 | -11.38 | No |
| Expanded | 0.0331583 | 0.193185 | 0.191937 | -25.29 | No |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L44) · [Proposals](../../proposals.jsonl#L44) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L44) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L44)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

A residual horizontal filter can invert part of the smear without mixing rows.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1, 16, (1, 5), padding=(0, 2), padding_mode='circular'), nn.GELU(), nn.Conv2d(16, 1, 1))

    def forward(self, x):
        return (x + self.net(x)).flatten(1)


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 399 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 6,256 | 0.159782 · 0.16149 | 0.160636 | 0.16675 · 0.162081 · 0.159401 | 0.162744 |
| **Reference** ✓ | 113 | 0.110784 · 0.109256 | 0.11002 | 0.124074 · 0.121265 · 0.124338 | 0.123226 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.0506165 on validation and +0.0395184 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.0296572, +0.0493796]. The required gains were 0.00160636 and 0.00162744, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 399 examples. The starter averaged 0.157578 and the selection averaged 0.12198. Signed gain was +0.0355983 with a 95% paired interval of [+0.0210012, +0.0501954]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.vision.horizontal-blur .grove/horizontal-blur-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L94) · [Held-out scores](../../../results/research-refits.jsonl#L94) · [Replication](../../../results/research-replication.jsonl#L94) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

# Capitalization in code and prose

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Small language models · `discovery.slm.letter-case`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Use 24 source bytes (non-ASCII bytes map to 128). Return logits for the two alternatives in the stated order. Recover lowercase s versus uppercase S missing between two 12-byte fragments of code or prose.

**Data** · Python source from scikit-learn (BSD-3-Clause, https://github.com/scikit-learn/scikit-learn). Reuses language.FILES and language._corpus('byte') with binary next-byte and restoration targets.

**Evaluation** · Separate scikit-learn modules per split. Deduplicate contexts before class balancing, excluding any seen in earlier splits.

**Objective** · Log loss ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · The two fragments face outward from the missing letter. The network sees case and punctuation patterns at three distances, the nearest nonblank on each side and local spelling. Sharing case features across letters lets it learn capitalization from relatively few examples.

The independent design won the validation comparison. Mean Log loss ↓ on the three selection seeds was 0.263275.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class CaseContext(nn.Module):
    def __init__(self):
        super().__init__()
        b = torch.arange(129)
        lower = (97 <= b) & (b <= 122)
        upper = (65 <= b) & (b <= 90)
        space = (b == 32) | (b == 9)
        punctuation = (b == 46) | (b == 33) | (b == 63)
        kinds = torch.stack([
            lower, upper, (48 <= b) & (b <= 57), b == 95, space,
            b == 10, punctuation, (b == 34) | (b == 39),
            (b == 40) | (b == 91), (b == 41) | (b == 93),
            b == 58, b == 44,
        ], dim=1)
        self.register_buffer("kinds", kinds.float())
        self.register_buffer("space", space)
        self.byte = nn.Embedding(129, 10)
        self.head = nn.Sequential(
            nn.Linear(2 * (4 * 12 + 2 * 10), 64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        # Put the character closest to the gap first on each side.
        sides = torch.stack((x[:, :12].flip(1), x[:, 12:]), dim=1)
        shape = self.kinds[sides]
        first = (~self.space[sides]).long().argmax(dim=2, keepdim=True)
        nearest = self.kinds[sides.gather(2, first).squeeze(2)]
        summaries = torch.cat((
            shape[:, :, 0], shape[:, :, :3].mean(2), shape.mean(2), nearest,
        ), dim=2)
        spelling = self.byte(sides[:, :, :2]).flatten(2)
        return self.head(torch.cat((2 * summaries, 0.4 * spelling), 2).flatten(1))


def build(task):
    return CaseContext()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.220144 | 0.626916 | 0.546072 | 0.00 | — |
| Independent | 0.187596 | 0.484889 | 0.482465 | +11.65 | Yes |
| Expanded | 0.204759 | 0.801603 | 0.753891 | -27.57 | No |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L23) · [Proposals](../../proposals.jsonl#L23) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L23) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L23)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

Learn distinct temporal filters per embedding channel to detect the start of a word.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(129, 16)
        self.filters = nn.Conv1d(16, 48, 6, groups=16)
        self.head = nn.Sequential(nn.GELU(), nn.Linear(48, 2))

    def forward(self, x):
        h = self.emb(x)
        return self.head(self.filters(h[:, 9:15].transpose(1, 2)).squeeze(2))


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 640 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 4,394 | 0.516139 · 0.528552 | 0.522345 | 0.59394 · 0.592949 · 0.68259 | 0.623159 |
| **Reference** ✓ | 2,498 | 0.27184 · 0.338785 | 0.305312 | 0.709945 · 0.436366 · 0.639732 | 0.595348 |

**Confirmed** · The locked model's signed gain over the starter was +0.217033 on validation and +0.0278114 on test. It won 2 of 3 pairs. The 95% paired interval is [-0.312306, +0.367928]. The required gains were 0.00522345 and 0.00623159, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 640 examples. The starter averaged 0.582469 and the selection averaged 0.642646. Signed gain was -0.0601774 with a 95% paired interval of [-0.186067, +0.0657123]. **Regressed**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.slm.letter-case .grove/letter-case-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L73) · [Held-out scores](../../../results/research-refits.jsonl#L73) · [Replication](../../../results/research-replication.jsonl#L73) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

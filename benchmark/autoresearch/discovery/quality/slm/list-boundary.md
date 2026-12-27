# Separator or block opener?

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Small language models · `discovery.slm.list-boundary`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Use 24 source bytes (non-ASCII bytes map to 128). Return logits for the two alternatives in the stated order. Restore a missing separator between the first 18 and last 6 bytes. Distinguish a comma from a colon, including slice notation and documentation.

**Data** · Python source from scikit-learn (BSD-3-Clause, https://github.com/scikit-learn/scikit-learn). Reuses language.FILES and language._corpus('byte') with binary next-byte and restoration targets.

**Evaluation** · Separate scikit-learn modules per split. Deduplicate contexts before class balancing, excluding any seen in earlier splits.

**Objective** · Log loss ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · The classifier sees the bytes next to the gap and the first nonblank in the continuation. Separate punctuation counts on each side preserve evidence of lists, brackets and line breaks even when variable-length names shift their positions.

The independent design won the validation comparison. Mean Log loss ↓ on the three selection seeds was 0.257759.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class SeparatorContext(nn.Module):
    def __init__(self):
        super().__init__()
        b = torch.arange(129)
        blank = (b == 32) | (b == 9)
        letters = ((97 <= b) & (b <= 122)) | ((65 <= b) & (b <= 90))
        syntax = torch.stack([
            letters, (48 <= b) & (b <= 57), b == 95, blank, b == 10,
            b == 39, b == 34, b == 40, b == 41, b == 91, b == 93,
            b == 123, b == 125, b == 44, b == 58, b == 46,
        ], dim=1)
        self.register_buffer("syntax", syntax.float())
        self.register_buffer("blank", blank)
        self.byte = nn.Embedding(129, 10)
        self.head = nn.Sequential(
            nn.Linear(5 * 26 + 2 * 16, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        left, right = x[:, :18], x[:, 18:]
        first = (~self.blank[right]).long().argmax(1, keepdim=True)
        neighbors = torch.cat((left[:, -2:], right[:, :2], right.gather(1, first)), 1)
        local = torch.cat((0.5 * self.byte(neighbors), 2 * self.syntax[neighbors]), 2)
        # Preserve the punctuation inventory on each side of the gap.
        history = self.syntax[left].sum(1).sqrt()
        continuation = self.syntax[right].sum(1).sqrt()
        return self.head(torch.cat((local.flatten(1), history, continuation), 1))


def build(task):
    return SeparatorContext()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.243692 | 0.316564 | 0.295707 | 0.00 | — |
| Independent | 0.228524 | 0.385998 | 0.300418 | -17.99 | No |
| Expanded | 0.228524 | 0.385998 | 0.300418 | -17.99 | No |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L25) · [Proposals](../../proposals.jsonl#L25) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L25) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L25)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

Combine short patterns around the gap with the strongest preceding clause cue.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(129, 16)
        self.conv = nn.Sequential(nn.Conv1d(16, 32, 4), nn.GELU())
        self.head = nn.Linear(64, 2)

    def forward(self, x):
        h = self.emb(x)
        z = self.conv(h.transpose(1, 2))
        return self.head(torch.cat([z[:, :, 16], z.amax(2)], 1))


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 4,394 | 0.610115 · 0.609163 | 0.609639 | 0.611725 · 0.603753 · 0.59638 | 0.603953 |
| **Reference** ✓ | 4,274 | 0.217897 · 0.208969 | 0.213433 | 0.318827 · 0.35432 · 0.3307 | 0.334616 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.396206 on validation and +0.269337 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.214782, +0.323893]. The required gains were 0.00609639 and 0.00603953, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.589902 and the selection averaged 0.294875. Signed gain was +0.295027 with a 95% paired interval of [+0.263474, +0.326581]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.slm.list-boundary .grove/list-boundary-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L75) · [Held-out scores](../../../results/research-refits.jsonl#L75) · [Replication](../../../results/research-replication.jsonl#L75) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

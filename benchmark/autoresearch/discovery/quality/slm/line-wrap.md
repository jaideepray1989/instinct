# Continue the line or break it?

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Small language models · `discovery.slm.line-wrap`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Use 24 source bytes (non-ASCII bytes map to 128). Return logits for the two alternatives in the stated order. Predict the next byte. Distinguish a space from a newline across prose and Python code.

**Data** · Python source from scikit-learn (BSD-3-Clause, https://github.com/scikit-learn/scikit-learn). Reuses language.FILES and language._corpus('byte') with binary next-byte and restoration targets.

**Evaluation** · Separate scikit-learn modules per split. Deduplicate contexts before class balancing, excluding any seen in earlier splits.

**Objective** · Log loss ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · The visible width, trailing blanks and character counts describe the current line. A convolution pools local phrases across the whole window, while the final bytes and nearest nonblank preserve punctuation that can indicate a break.

The independent design won the validation comparison. Mean Log loss ↓ on the three selection seeds was 0.322182.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class LineContext(nn.Module):
    def __init__(self):
        super().__init__()
        b = torch.arange(129)
        blank = (b == 32) | (b == 9)
        kinds = torch.stack([
            (97 <= b) & (b <= 122), (65 <= b) & (b <= 90),
            (48 <= b) & (b <= 57), b == 95, blank, b == 10, b == 46,
            b == 44, b == 58, (b == 34) | (b == 39),
            (b == 40) | (b == 91) | (b == 123),
            (b == 41) | (b == 93) | (b == 125),
        ], dim=1)
        self.register_buffer("kinds", kinds.float())
        self.register_buffer("blank", blank)
        self.byte = nn.Embedding(129, 12)
        self.phrases = nn.Sequential(nn.Conv1d(24, 32, 3), nn.GELU())
        self.head = nn.Sequential(
            nn.Linear(3 * 24 + 32 + 12 + 2, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        rev = x.flip(1)
        tokens = torch.cat((0.5 * self.byte(rev), 2 * self.kinds[rev]), 2)
        # Count the visible part of the current line, including indentation.
        line = (rev != 10).cumprod(1)
        width = line.sum(1, keepdim=True)
        style = (self.kinds[rev] * line.unsqueeze(2)).sum(1).sqrt()
        spaces = self.blank[rev].cumprod(1).sum(1, keepdim=True)
        index = spaces.clamp_max(x.size(1) - 1).unsqueeze(2)
        last = tokens.gather(1, index.expand(-1, -1, 24)).squeeze(1)
        context = self.phrases(tokens.transpose(1, 2)).mean(2)
        tail = tokens[:, :2].flatten(1)
        features = torch.cat((tail, last, context, style, width / 12, spaces / 4), 1)
        return self.head(features)


def build(task):
    return LineContext()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.343358 | 0.345145 | 0.354789 | 0.00 | — |
| Independent | 0.335556 | 0.359024 | 0.353395 | -3.87 | No |
| Expanded | 0.335556 | 0.359024 | 0.353395 | -3.87 | No |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L24) · [Proposals](../../proposals.jsonl#L24) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L24) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L24)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

A recurrent state can accumulate indentation runs while remembering the last operator.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(129, 16)
        self.cell = nn.GRU(16, 32, batch_first=True)
        self.head = nn.Linear(32, 2)

    def forward(self, x):
        h = self.emb(x)
        return self.head(self.cell(h)[1][0])


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 4,394 | 0.592342 · 0.590896 | 0.591619 | 0.628678 · 0.621872 · 0.613871 | 0.621473 |
| **Reference** ✓ | 6,930 | 0.358306 · 0.358784 | 0.358545 | 0.374821 · 0.366442 · 0.355306 | 0.365523 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.233074 on validation and +0.25595 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.249996, +0.261904]. The required gains were 0.00591619 and 0.00621473, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.635059 and the selection averaged 0.388799. Signed gain was +0.246259 with a 95% paired interval of [+0.240026, +0.252492]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.slm.line-wrap .grove/line-wrap-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L74) · [Held-out scores](../../../results/research-refits.jsonl#L74) · [Replication](../../../results/research-replication.jsonl#L74) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

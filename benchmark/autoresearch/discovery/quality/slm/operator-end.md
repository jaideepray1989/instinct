# Assignment or expression close?

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Small language models · `discovery.slm.operator-end`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Use 24 source bytes (non-ASCII bytes map to 128). Return logits for the two alternatives in the stated order. Predict the next byte. Discriminate an equals sign from a closing parenthesis.

**Data** · Python source from scikit-learn (BSD-3-Clause, https://github.com/scikit-learn/scikit-learn). Reuses language.FILES and language._corpus('byte') with binary next-byte and restoration targets.

**Evaluation** · Separate scikit-learn modules per split. Deduplicate contexts before class balancing, excluding any seen in earlier splits.

**Objective** · Log loss ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · The final three bytes and the delimiter before the last name describe the immediate expression. Bracket balances and punctuation counts over two spans give the classifier longer-range evidence about unfinished calls and assignment syntax.

The independent design won the validation comparison. Mean Log loss ↓ on the three selection seeds was 0.284153.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class ExpressionContext(nn.Module):
    def __init__(self):
        super().__init__()
        b = torch.arange(129)
        letter = ((97 <= b) & (b <= 122)) | ((65 <= b) & (b <= 90))
        digit = (48 <= b) & (b <= 57)
        self.register_buffer("name", letter | digit | (b == 95))
        syntax = torch.stack([
            letter, digit, b == 95, b == 32, b == 10, b == 46, b == 44,
            b == 61, b == 58, (b == 39) | (b == 34),
            b == 40, b == 41, b == 91, b == 93, b == 123, b == 125,
        ], dim=1)
        self.register_buffer("syntax", syntax.float())
        self.byte = nn.Embedding(129, 12)
        self.head = nn.Sequential(
            nn.Linear(4 * 28 + 2 * 16 + 3, 64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        rev = x.flip(1)
        length = self.name[rev].cumprod(1).sum(1, keepdim=True)
        before = rev.gather(1, length.clamp_max(x.size(1) - 1))
        near = torch.cat((rev[:, :3], before), dim=1)
        suffix = torch.cat((0.5 * self.byte(near), 2 * self.syntax[near]), 2)
        counts = self.syntax[rev].sum(1)
        # Keep separate nesting information for the three bracket types.
        balance = counts[:, 10::2] - counts[:, 11::2]
        recent = self.syntax[rev[:, :8]].sum(1)
        return self.head(torch.cat((
            suffix.flatten(1), counts.sqrt(), recent.sqrt(), balance,
        ), dim=1))


def build(task):
    return ExpressionContext()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.277485 | 0.376403 | 0.387406 | 0.00 | — |
| Independent | 0.266559 | 0.329295 | 0.326773 | +12.52 | Yes |
| Expanded | 0.266559 | 0.329295 | 0.326773 | +12.52 | Yes |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L28) · [Proposals](../../proposals.jsonl#L28) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L28) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L28)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

Let the last token query the preceding window and retain its own identity via a direct path.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(129, 16)
        self.att = nn.MultiheadAttention(16, 2, batch_first=True)
        self.head = nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 2))

    def forward(self, x):
        h = self.emb(x)
        q = h[:, -1:]
        z = self.att(q, h, h, need_weights=False)[0]
        return self.head(torch.cat([q, z], 2).squeeze(1))


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 4,394 | 0.591599 · 0.571507 | 0.581553 | 0.789969 · 0.781964 · 0.950298 | 0.840744 |
| **Reference** ✓ | 4,274 | 0.40563 · 0.380283 | 0.392956 | 0.473091 · 0.412012 · 0.445313 | 0.443472 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.188597 on validation and +0.397272 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.15635, +0.638193]. The required gains were 0.00581553 and 0.00840744, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.793236 and the selection averaged 0.446455. Signed gain was +0.346781 with a 95% paired interval of [-0.0407231, +0.734285]. **Confirmed**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.slm.operator-end .grove/operator-end-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L78) · [Held-out scores](../../../results/research-refits.jsonl#L78) · [Replication](../../../results/research-replication.jsonl#L78) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

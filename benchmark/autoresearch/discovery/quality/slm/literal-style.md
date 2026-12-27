# Single or double quote?

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Small language models · `discovery.slm.literal-style`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Use 24 source bytes (non-ASCII bytes map to 128). Return logits for the two alternatives in the stated order. Infer the byte immediately before this window. Was it a single quote or a double quote?

**Data** · Python source from scikit-learn (BSD-3-Clause, https://github.com/scikit-learn/scikit-learn). Reuses language.FILES and language._corpus('byte') with binary next-byte and restoration targets.

**Evaluation** · Separate scikit-learn modules per split. Deduplicate contexts before class balancing, excluding any seen in earlier splits.

**Objective** · Log loss ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · A convolution encodes short contexts including escapes and neighboring punctuation. Pooling around visible quotes favors the first occurrences. The prefix and overall character distribution retain evidence of style in windows without a visible closing quote.

The independent design won the validation comparison. Mean Log loss ↓ on the three selection seeds was 0.29238.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class QuotationContext(nn.Module):
    def __init__(self):
        super().__init__()
        b = torch.arange(129)
        syntax = torch.stack([
            b == 39, b == 34, b == 92, b == 32, b == 10, b == 44,
            (97 <= b) & (b <= 122), (65 <= b) & (b <= 90),
            (48 <= b) & (b <= 57), b == 95,
        ], dim=1)
        self.register_buffer("syntax", syntax.float())
        self.byte = nn.Embedding(129, 10)
        self.phrases = nn.Sequential(nn.Conv1d(20, 32, 3, padding=1), nn.GELU())
        self.head = nn.Sequential(
            nn.Linear(2 * 20 + 2 * 32 + 10, 48),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(48, 2),
        )

    def forward(self, x):
        syntax = self.syntax[x]
        tokens = torch.cat((0.5 * self.byte(x), 2 * syntax), dim=2)
        local = self.phrases(tokens.transpose(1, 2))
        # Pool the neighborhoods of visible quotes, favoring nearby ones.
        quote = syntax[:, :, :2].sum(2)
        weights = quote / quote.cumsum(1).clamp_min(1).square()
        quoted = (local * weights.unsqueeze(1)).sum(2)
        prefix = tokens[:, :2].flatten(1)
        style = syntax.sum(1).sqrt()
        features = torch.cat((prefix, quoted, local.mean(2), style), dim=1)
        return self.head(features)


def build(task):
    return QuotationContext()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.289308 | 0.239315 | 0.220492 | 0.00 | — |
| Independent | 0.308685 | 0.341621 | 0.325199 | -32.20 | No |
| Expanded | 0.308685 | 0.341621 | 0.325199 | -32.20 | No |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L26) · [Proposals](../../proposals.jsonl#L26) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L26) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L26)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

A character convolution can recognize repeated quote runs, while pooling across the context also captures other delimiters.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(129, 16)
        self.conv = nn.Sequential(nn.Conv1d(16, 48, 3), nn.GELU())
        self.head = nn.Linear(96, 2)

    def forward(self, x):
        h = self.emb(x)
        z = self.conv(h.transpose(1, 2))
        return self.head(torch.cat([z.mean(2), z.amax(2)], 1))


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 4,394 | 0.422629 · 0.406806 | 0.414717 | 0.500494 · 0.487646 · 0.468621 | 0.485587 |
| **Reference** ✓ | 4,610 | 0.299774 · 0.319772 | 0.309773 | 0.446703 · 0.463788 · 0.524071 | 0.478187 |

**Confirmed** · The locked model's signed gain over the starter was +0.104945 on validation and +0.00739982 on test. It won 2 of 3 pairs. The 95% paired interval is [-0.132829, +0.147629]. The required gains were 0.00414717 and 0.00485587, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.550152 and the selection averaged 0.418378. Signed gain was +0.131774 with a 95% paired interval of [-0.169468, +0.433017]. **Confirmed**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.slm.literal-style .grove/literal-style-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L76) · [Held-out scores](../../../results/research-refits.jsonl#L76) · [Replication](../../../results/research-replication.jsonl#L76) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

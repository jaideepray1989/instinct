# Parenthesis or square bracket?

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Small language models · `discovery.slm.call-or-index`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Use 24 source bytes (non-ASCII bytes map to 128). Return logits for the two alternatives in the stated order. Predict the next byte. Distinguish an opening parenthesis from an opening square bracket.

**Data** · Python source from scikit-learn (BSD-3-Clause, https://github.com/scikit-learn/scikit-learn). Reuses language.FILES and language._corpus('byte') with binary next-byte and restoration targets.

**Evaluation** · Separate scikit-learn modules per split. Deduplicate contexts before class balancing, excluding any seen in earlier splits.

**Objective** · Log loss ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Hard Discovery

Beat the incumbent below on validation and both held-out workloads. The original starter and incumbent count as two of eight trials.

**Incumbent** · A short convolution reads source patterns across the window. A second path isolates the last identifier, its length and the boundary before it. This gives the classifier access to both the receiver syntax and the spelling of unfamiliar names.

The independent design won the validation comparison. Mean Log loss ↓ on the three selection seeds was 0.548508.

<details><summary>Incumbent PyTorch model</summary>

```python
import torch
from torch import nn


class CallContext(nn.Module):
    def __init__(self):
        super().__init__()
        b = torch.arange(129)
        lower = (97 <= b) & (b <= 122)
        upper = (65 <= b) & (b <= 90)
        digit = (48 <= b) & (b <= 57)
        self.register_buffer("in_name", lower | upper | digit | (b == 95))
        kinds = torch.stack([
            lower, upper, digit, b == 95, b == 32, b == 10, b == 46,
            b == 40, b == 41, b == 91, b == 93, (b == 34) | (b == 39),
        ], dim=1)
        self.register_buffer("kinds", kinds.float())
        self.byte = nn.Embedding(129, 12)
        self.context = nn.Sequential(nn.Conv1d(24, 32, 3), nn.GELU())
        self.head = nn.Sequential(
            nn.Linear(4 * 24 + 32 + 1, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        tokens = torch.cat((0.5 * self.byte(x), 2 * self.kinds[x]), dim=2)
        # Identify the terminal name and the punctuation that introduced it.
        mask = self.in_name[x].flip(1).cumprod(1).flip(1)
        length = mask.sum(1, keepdim=True)
        name = (tokens * mask.unsqueeze(2)).sum(1) / length.clamp_min(1)
        index = (x.size(1) - 1 - length).clamp_min(0)
        before = tokens.gather(1, index.unsqueeze(2).expand(-1, -1, 24)).squeeze(1)
        context = self.context(tokens.transpose(1, 2)).mean(2)
        suffix = tokens[:, -2:].flatten(1)
        return self.head(torch.cat((suffix, before, name, context, length / 4), 1))


def build(task):
    return CallContext()
```

</details>

| Locked design | Validation | Pack 1 | Pack 2 | Points | Confirmed |
|---|---:|---:|---:|---:|---|
| Incumbent | 0.575661 | 0.486671 | 0.44321 | 0.00 | — |
| Independent | 0.558431 | 0.476434 | 0.444635 | -0.32 | No |
| Expanded | 0.558431 | 0.476434 | 0.444635 | -0.32 | No |

[Scoring](../../../SCORING.md#hard-discovery) · [Incumbent selection](../../../results/discovery-incumbents.jsonl#L22) · [Proposals](../../proposals.jsonl#L22) · [Locked trials](../../../results/discovery-hard/sessions.jsonl#L22) · [Paired scores](../../../results/discovery-hard/refits.jsonl#L22)

## Classic reference experiment

The following historical example uses the original starter, scoring rules and test packs. Its measurements are separate from the hard comparison.

### Architectural intervention

A recurrent suffix encoder can distinguish punctuation attached to identifiers from brackets in prose.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(129, 16)
        self.encoder = nn.GRU(16, 24, batch_first=True)
        self.head = nn.Linear(40, 2)

    def forward(self, x):
        h = self.emb(x)
        z = self.encoder(h)[1][0]
        return self.head(torch.cat([z, h.mean(1)], 1))


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 4,394 | 0.690955 · 0.677144 | 0.68405 | 0.603001 · 0.569256 · 0.606162 | 0.592806 |
| **Reference** ✓ | 5,170 | 0.626206 · 0.615691 | 0.620948 | 0.40654 · 0.439582 · 0.438713 | 0.428278 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.0631013 on validation and +0.164528 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.0813367, +0.247719]. The required gains were 0.0068405 and 0.00592806, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.629252 and the selection averaged 0.448459. Signed gain was +0.180793 with a 95% paired interval of [+0.114242, +0.247343]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.slm.call-or-index .grove/call-or-index-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L72) · [Held-out scores](../../../results/research-refits.jsonl#L72) · [Replication](../../../results/research-replication.jsonl#L72) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

# Parenthesis or square bracket?

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Small language models · `discovery.slm.call-or-index`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Use 24 source bytes (non-ASCII bytes map to 128). Return logits for the two alternatives in the stated order. Predict the next byte. Distinguish an opening parenthesis from an opening square bracket.

**Data** · Python source from scikit-learn (BSD-3-Clause, https://github.com/scikit-learn/scikit-learn). Reuses language.FILES and language._corpus('byte') with binary next-byte and restoration targets.

**Evaluation** · Separate scikit-learn modules per split. Deduplicate contexts before class balancing, excluding any seen in earlier splits.

**Objective** · Log loss ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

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

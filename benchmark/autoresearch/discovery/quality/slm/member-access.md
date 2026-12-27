# Member separator or name continuation?

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Small language models · `discovery.slm.member-access`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Use 24 source bytes (non-ASCII bytes map to 128). Return logits for the two alternatives in the stated order. Predict the next byte. Distinguish a dot from an underscore in expressions and identifiers.

**Data** · Python source from scikit-learn (BSD-3-Clause, https://github.com/scikit-learn/scikit-learn). Reuses language.FILES and language._corpus('byte') with binary next-byte and restoration targets.

**Evaluation** · Separate scikit-learn modules per split. Deduplicate contexts before class balancing, excluding any seen in earlier splits.

**Objective** · Log loss ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Separate the suffix from the entire context so identifier endings survive averaging.

The researcher receives a starter with no list of edits. The operator locked the following example implementation regardless of validation rank.

<details><summary>Reference PyTorch model</summary>

```python
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(129, 16)
        self.head = nn.Sequential(nn.Linear(80, 48), nn.GELU(), nn.Linear(48, 2))

    def forward(self, x):
        h = self.emb(x)
        return self.head(torch.cat([h.mean(1), h[:, -4:].flatten(1)], 1))


def build(task):
    return Model()
```

</details>

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 4,394 | 0.648185 · 0.650381 | 0.649283 | 0.647657 · 0.684571 · 0.711439 | 0.681223 |
| **Reference** ✓ | 6,050 | 0.421462 · 0.443481 | 0.432471 | 0.491973 · 0.513523 · 0.531729 | 0.512408 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.216812 on validation and +0.168814 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.138589, +0.19904]. The required gains were 0.00649283 and 0.00681223, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.658457 and the selection averaged 0.517968. Signed gain was +0.140489 with a 95% paired interval of [+0.0425423, +0.238436]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export discovery.slm.member-access .grove/member-access-packet`

[Task and model code](../../../discovery.py) · [Locked validation trials](../../../results/research-search.jsonl#L77) · [Held-out scores](../../../results/research-refits.jsonl#L77) · [Replication](../../../results/research-replication.jsonl#L77) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

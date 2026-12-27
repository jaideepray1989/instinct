# Continue the line or break it?

[AutoResearch](../../../README.md) › [Discovery](../../README.md) › Small language models · `discovery.slm.line-wrap`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Use 24 source bytes (non-ASCII bytes map to 128). Return logits for the two alternatives in the stated order. Predict the next byte. Distinguish a space from a newline across prose and Python code.

**Data** · Python source from scikit-learn (BSD-3-Clause, https://github.com/scikit-learn/scikit-learn). Reuses language.FILES and language._corpus('byte') with binary next-byte and restoration targets.

**Evaluation** · Separate scikit-learn modules per split. Deduplicate contexts before class balancing, excluding any seen in earlier splits.

**Objective** · Log loss ↓. Each architecture trains for 80 AdamW steps at learning rate 0.005, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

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

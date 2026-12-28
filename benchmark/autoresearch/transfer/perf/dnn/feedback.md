# How compactly can a recommender use both likes and dislikes?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Neural ranking and ads · perf · `transfer.dnn.feedback`

## Experiment

A profile stores separate four-dimensional averages for likes and dislikes. Each new video is in the same space. Compare ways of combining the two sources of feedback. Score the same sixteen candidates with a shared neural network.

**Objective** · Minimize model elements. Mean NDCG@10 may worsen by at most 0.02 absolute against the paired starter.

**Data** · Simulated choice data. Choices favor agreement with likes and penalize similarity to dislikes.

**Held-out workload** · The two feedback profiles overlap more often.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| features | `raw` | `two-scores`, `contrast` |
| width | `32` | `16`, `8` |

Run `python -m benchmark.autoresearch show transfer.dnn.feedback` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | features=raw · width=32 | 449 | 0.693824 | Yes |
| 2 | features=raw · width=8 | 113 | 0.595916 | No |
| 3 | features=two-scores · width=16 | 65 | 0.71812 | Yes |
| 4 | features=raw · width=16 | 225 | 0.669881 | No |
| 5 | features=contrast · width=32 | 193 | 0.713028 | Yes |
| 6 | features=two-scores · width=32 | 129 | 0.719433 | Yes |
| **7** ✓ | features=contrast · width=8 | 49 | 0.709119 | Yes |
| 8 | features=contrast · width=16 | 97 | 0.70942 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 7 and the starter were retrained with the same three new seeds.

| Refit | Starter NDCG@10 ↑ | Selected NDCG@10 ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.596267 | 0.590491 | -0.00577663 |
| 2 | 0.581672 | 0.593013 | +0.0113414 |
| 3 | 0.57524 | 0.595828 | +0.0205877 |
| **Mean** | 0.584393 | 0.593111 | **+0.00871748** |

Model size changed from 449 to 49 elements (89.1% saved). The quality gate passed.

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 9 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test NDCG@10 ↑ |
|---|---|---:|---:|
| Starter | features=raw · width=32 | 449 | 0.584883 |
| Reference | features=two-scores · width=8 | 33 | 0.597553 |
| Control | Trial 7 | 49 | 0.578322 |

These scores come from a private pack drawn after the held-out result above. The control reached **96%** of the reference gain.

[Model and data code](../../../recsys.py) · [All trials](../../../results/search.jsonl#L23) · [Refits](../../../results/refits.jsonl#L23)

# Can a feed ranker handle unreliable image or caption embeddings?

[Instinct](../../../README.md) › [Transfer](../../README.md) › Neural ranking and ads · quality · `transfer.dnn.creative`

## Experiment

A viewer profile, image and caption each supply four coordinates. An ingestion flag marks which source passed review. Choose a way to combine the two modalities. Score the same sixteen candidates with a shared neural network.

**Objective** · Maximize NDCG@10.

**Data** · Simulated choice data. One informative modality and one noisy modality per candidate with an observed reliability flag.

**Held-out workload** · The distribution of reliable modalities changes.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| features | `raw` | `two-scores`, `routed` |
| width | `32` | `16`, `8` |

Run `python -m benchmark.autoresearch show transfer.dnn.creative` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | NDCG@10 ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | features=raw · width=32 | 481 | 0.522949 | Yes |
| 2 | features=routed · width=32 | 193 | 0.677811 | Yes |
| 3 | features=two-scores · width=16 | 81 | 0.624837 | Yes |
| 4 | features=two-scores · width=8 | 41 | 0.5948 | Yes |
| 5 | features=two-scores · width=32 | 161 | 0.649722 | Yes |
| 6 | features=routed · width=8 | 49 | 0.679475 | Yes |
| **7** ✓ | features=routed · width=16 | 97 | 0.680835 | Yes |
| 8 | features=raw · width=16 | 241 | 0.504933 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 7 and the starter were retrained with the same three new seeds.

| Refit | Starter NDCG@10 ↑ | Selected NDCG@10 ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 0.446863 | 0.679294 | +0.232431 |
| 2 | 0.435188 | 0.675534 | +0.240346 |
| 3 | 0.4457 | 0.67867 | +0.232971 |
| **Mean** | 0.442583 | 0.677833 | **+0.235249** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 9 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test NDCG@10 ↑ |
|---|---|---:|---:|
| Starter | features=raw · width=32 | 481 | 0.46192 |
| Reference | features=routed · width=16 | 97 | 0.659066 |
| Control | Trial 7 | 97 | 0.659066 |

These scores come from a private pack drawn after the held-out result above. The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../recsys.py) · [All trials](../../../results/search.jsonl#L22) · [Refits](../../../results/refits.jsonl#L22)

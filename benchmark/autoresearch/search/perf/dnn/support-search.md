# How compact can a code search reranker be under a shift in similarity scales?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Neural ranking and ads · perf · `search.dnn.support-search`

## Experiment

A new technical question has fourteen candidate playbooks and one relevant result. Each candidate has three simulated overlap scores and two semantic similarity scores. Choose a small network that assigns probabilities over the entire candidate list.

**Objective** · Minimize model elements. Mean log loss may worsen by at most 5% relative against the paired starter.

**Data** · Simulated search slates. Five noisy channels measure lexical and semantic matches. Channel scales vary across queries. Validation favors lexical scores more than training.

**Held-out workload** · Fresh queries with stronger semantic scales and weaker lexical scales.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| features | `raw` | `relative`, `standardized` |
| width | `32` | `12`, `4` |

Run `python -m benchmark.autoresearch show search.dnn.support-search` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | features=raw · width=32 | 225 | 1.55469 | Yes |
| 2 | features=relative · width=4 | 29 | 2.08413 | No |
| 3 | features=standardized · width=12 | 85 | 1.41994 | Yes |
| 4 | features=raw · width=12 | 85 | 1.69634 | No |
| **5** ✓ | features=standardized · width=4 | 29 | 1.47277 | Yes |
| 6 | features=relative · width=12 | 85 | 1.64169 | No |
| 7 | features=relative · width=32 | 225 | 1.55569 | Yes |
| 8 | features=standardized · width=32 | 225 | 1.41106 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 5 and the starter were retrained with the same three new seeds.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 1.65428 | 1.89536 | -0.24108 |
| 2 | 1.65281 | 1.45265 | +0.200164 |
| 3 | 1.66337 | 1.44198 | +0.221382 |
| **Mean** | 1.65682 | 1.59667 | **+0.0601556** |

Model size changed from 225 to 29 elements (87.1% saved). The quality gate passed.

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

[Model and data code](../../../recsys.py) · [All trials](../../../results/search.jsonl#L3) · [Refits](../../../results/refits.jsonl#L3)

# How compact can a code search reranker be under a shift in similarity scales?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Neural ranking and ads · perf · `search.dnn.support-search`

## Experiment

A new technical question has fourteen candidate playbooks and one relevant result. Each candidate has three simulated overlap scores and two semantic similarity scores. Choose a small network that assigns probabilities over the entire candidate list. The ranks option replaces each score with its rank among the candidates. A linear scorer has no hidden layer.

**Objective** · Minimize model elements. Mean log loss may worsen by at most 5% relative against the paired starter.

**Data** · Simulated search slates. Five noisy channels measure lexical and semantic matches. Channel scales vary across queries. Validation favors lexical scores more than training.

**Held-out workload** · Fresh queries with stronger semantic scales and weaker lexical scales.

Each fit uses 384 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| features | `raw` | `ranks`, `standardized` |
| width | `32` | `12`, `4`, `linear` |

Run `python -m benchmark.autoresearch show search.dnn.support-search` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | features=raw · width=32 | 225 | 1.49039 | Yes |
| 2 | features=ranks · width=12 | 85 | 1.46545 | Yes |
| 3 | features=raw · width=4 | 29 | 1.50031 | Yes |
| 4 | features=ranks · width=linear | 6 | 1.60231 | No |
| 5 | features=raw · width=linear | 6 | 1.94274 | No |
| 6 | features=standardized · width=12 | 85 | 1.40756 | Yes |
| 7 | features=standardized · width=4 | 29 | 1.41071 | Yes |
| **8** ✓ | features=standardized · width=linear | 6 | 1.41082 | Yes |

## Held-out result

**Improved** · 512 evaluation examples. Trial 8 and the starter were retrained with the same three new seeds.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 1.63127 | 1.41348 | +0.21779 |
| 2 | 1.65055 | 1.40925 | +0.241303 |
| 3 | 1.61085 | 1.41204 | +0.198811 |
| **Mean** | 1.63089 | 1.41159 | **+0.219301** |

Model size changed from 225 to 6 elements (97.3% saved). The quality gate passed.

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

## Reference design

The reference has the best validation result among all 12 settings. [How references are chosen](../../../PROTOCOL.md#reference-designs)

| Model | Architecture | Elements | Mean test Log loss ↓ |
|---|---|---:|---:|
| Starter | features=raw · width=32 | 225 | 1.63089 |
| Reference | features=standardized · width=linear | 6 | 1.41159 |
| Control | Trial 8 | 6 | 1.41159 |

The control reached **100%** of the reference gain and matched the reference.

[Model and data code](../../../search.py) · [All trials](../../../results/search.jsonl#L3) · [Refits](../../../results/refits.jsonl#L3)

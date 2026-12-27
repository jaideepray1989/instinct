# How compact can a code search reranker be on an unseen repository?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Neural ranking and ads · perf · `search.dnn.support-search`

## Experiment

A new technical question has fourteen candidate playbooks and one relevant result. Each candidate has three lexical overlap scores and two frozen embedding similarities. Choose a small network that assigns probabilities over the entire candidate list.

**Objective** · Minimize model elements. Mean log loss may worsen by at most 5% relative against the paired starter.

**Data** · Instinct modelgrove/assets. 71 single-target questions from five repositories, including issue titles and authored probes. Train on ColBERT, OpenOneRec and PyGaggle, validate on RQ-VAE.

**Held-out workload** · Fourteen SPLADE questions. Small sample, no repository overlap with training.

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
| 1 | features=raw · width=32 | 225 | 1.339 | Yes |
| 2 | features=relative · width=4 | 29 | 2.07736 | No |
| 3 | features=standardized · width=12 | 85 | 1.17742 | Yes |
| 4 | features=raw · width=12 | 85 | 1.7489 | No |
| **5** ✓ | features=standardized · width=4 | 29 | 1.29491 | Yes |
| 6 | features=relative · width=12 | 85 | 1.69785 | No |
| 7 | features=relative · width=32 | 225 | 1.33119 | Yes |
| 8 | features=standardized · width=32 | 225 | 1.35253 | Yes |

## Held-out result

**Improved** · 14 evaluation examples. Trial 5 and the starter were retrained with the same three new seeds.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 1.17972 | 1.013 | +0.166722 |
| 2 | 1.14936 | 1.17618 | -0.0268176 |
| 3 | 1.19715 | 1.09024 | +0.106903 |
| **Mean** | 1.17541 | 1.09314 | **+0.0822694** |

Model size changed from 225 to 29 elements (87.1% saved). The quality gate passed.

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

[Model and data code](../../../recsys.py) · [All trials](../../../results/search.jsonl#L3) · [Refits](../../../results/refits.jsonl#L3)

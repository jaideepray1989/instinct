# L14 reranking experiment

Trial 6 led all six tasks. Mean validation NDCG@10 rose from 0.068366 at baseline to 0.082657 after wave 1 and 0.085482 after wave 2. Each task has equal weight.

The MovieLens and Patio pilots favored count normalization and short histories. The better history length differed by dataset. I combined the three- and five-item signals, kept a standardized neural score, and tested how much to weight text and collaborative evidence.

Trial 2, which emphasized shared reviewers, item pairs and popularity, won on Instruments. Trials 1 and 2 were close on Music. The text-heavy trial 3 trailed both on all six tasks. Wave 2 kept more text weight on Music. I tested more weight on shared reviewers, pooling edge counts before taking the logarithm, and a blend with an explicit same-day term. That last blend won. The trials changed several weights together, so they cannot isolate the effect of same-day reviews.

| Task | Baseline | Best wave 1 (trial) | Wave 2 (trial 6) |
|---|---:|---:|---:|
| Instruments GR | 0.0438760 | 0.0604488 (2) | 0.0611330 |
| Instruments SLM | 0.0491442 | 0.0625696 (2) | 0.0636820 |
| Instruments DNN | 0.0459863 | 0.0606842 (2) | 0.0617057 |
| Music GR | 0.0928833 | 0.1048956 (1) | 0.1098792 |
| Music SLM | 0.0877645 | 0.1041348 (2) | 0.1083700 |
| Music DNN | 0.0905402 | 0.1032086 (1) | 0.1081233 |

These scores measure validation performance. Test performance remains unknown.

# Architecture Search · AutoResearch

[All experiments](../README.md) · [Protocol](../PROTOCOL.md) · [Suite settings](../configs/suites.json) · 20 tasks

List this suite with `python -m benchmark.autoresearch list --suite search`.

Each question opens a task with the architecture choices, all eight trials and paired refits. These pages disclose the random control results and the [reference designs](../PROTOCOL.md#reference-designs). Use the export command for a blind session.

## Quality (12)

### Small language models

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `search.slm.alerts` | [How can a monitor tell which service is still failing?](quality/slm/alerts.md) | Log loss ↓ | Improved | 92% |
| `search.slm.byte` | [How should a small decoder predict the next source byte?](quality/slm/byte.md) | Log loss ↓ | Starter retained | 0% |
| `search.slm.nesting` | [What memory tracks the innermost open bracket?](quality/slm/nesting.md) | Log loss ↓ | Improved | 86% |
| `search.slm.token-kind` | [What context predicts the next Python token category?](quality/slm/token-kind.md) | Log loss ↓ | Starter retained | 0% |

### Generative retrieval

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `search.gr.lessons` | [How should a course recommender learn which lesson comes next?](quality/gr/lessons.md) | NDCG@10 ↑ | Improved | 98% |
| `search.gr.session-turn` | [How quickly should a music decoder adapt to a new listening session?](quality/gr/session-turn.md) | NDCG@10 ↑ | Improved | 100% |

### Neural ranking and ads

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `search.dnn.ad-fields` | [How should a conversion model combine dense fields at different scales?](quality/dnn/ad-fields.md) | Log loss ↓ | Improved | 100% |
| `search.dnn.bundle` | [Which interactions help a store recommend compatible accessories?](quality/dnn/bundle.md) | NDCG@10 ↑ | Improved | 100% |

### Computer vision

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `search.vision.patch-positions` | [How should an attention model encode tiny handwriting patches?](quality/vision/patch-positions.md) | Log loss ↓ | Improved | 100% |
| `search.vision.scan-pairs` | [How should two scans be compared to verify a digit match?](quality/vision/scan-pairs.md) | Accuracy ↑ | Regressed | 0% |

### Tabular models

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `search.tabular.tariff` | [How should a pricing model read numeric fields with sharp cutoffs?](quality/tabular/tariff.md) | RMSE ↓ | Improved | 100% |

### Set models

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `search.sets.batch-defect` | [Which pooling rule can flag a single bad part in an unordered batch?](quality/sets/batch-defect.md) | Accuracy ↑ | Improved | 100% |

## Performance under a quality constraint (8)

### Small language models

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `search.slm.indent` | [Can a compact head anticipate indentation changes?](perf/slm/indent.md) | Accuracy ↑ | Improved | 100% |
| `search.slm.lag` | [Can a mixer recover a fixed-lag token?](perf/slm/lag.md) | Accuracy ↑ | Improved | 95% |

### Generative retrieval

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `search.gr.basket-compression` | [How small can a decoder for repeat grocery orders be?](perf/gr/basket-compression.md) | NDCG@10 ↑ | Improved | 89% |

### Neural ranking and ads

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `search.dnn.support-search` | [How compact can a code search reranker be under a shift in similarity scales?](perf/dnn/support-search.md) | Log loss ↓ | Improved | 100% |

### Computer vision

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `search.vision.digit-pooling` | [How small can a digit CNN be while preserving accuracy?](perf/vision/digit-pooling.md) | Accuracy ↑ | Quality gate failed | 0% |
| `search.vision.thumbnail` | [How can a compact decoder restore an 8×8 scan from 16 pixels?](perf/vision/thumbnail.md) | RMSE ↓ | Improved | 100% |

### Tabular models

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `search.tabular.cultivar` | [How small can a wine classifier be with thirteen chemical measurements?](perf/tabular/cultivar.md) | Accuracy ↑ | Improved | 100% |

### Time series

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `search.temporal.demand-cycle` | [Can a compact model forecast several points of the next demand cycle?](perf/temporal/demand-cycle.md) | RMSE ↓ | Improved | 100% |

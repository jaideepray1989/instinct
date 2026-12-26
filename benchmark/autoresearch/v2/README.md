# V2 · AutoResearch

[All experiments](../README.md) · [Protocol](../PROTOCOL.md) · 20 tasks

Each question opens a task with the architecture choices, all eight trials and paired refits. These pages disclose the random control results. Use the export command for a blind session.

## Quality (12)

### Small language models

| Task | Architecture question | Metric | Control result |
|---|---|---|---|
| `v2-slm-byte` | [How should a small decoder predict the next source byte?](quality/slm/byte.md) | Log loss ↓ | Starter retained |
| `v2-slm-marked` | [How can a decoder copy the value following a marker?](quality/slm/marked.md) | Log loss ↓ | Starter retained |
| `v2-slm-motif` | [Can a short motif be detected anywhere in a stream?](quality/slm/motif.md) | Log loss ↓ | Regressed |
| `v2-slm-token-kind` | [What context predicts the next Python token category?](quality/slm/token-kind.md) | Log loss ↓ | Starter retained |

### Generative retrieval

| Task | Architecture question | Metric | Control result |
|---|---|---|---|
| `v2-gr-lessons` | [How should a course recommender learn which lesson comes next?](quality/gr/lessons.md) | NDCG@10 ↑ | Improved |
| `v2-gr-session-turn` | [How quickly should a music decoder adapt to a new listening session?](quality/gr/session-turn.md) | NDCG@10 ↑ | Improved |

### Neural ranking and ads

| Task | Architecture question | Metric | Control result |
|---|---|---|---|
| `v2-dnn-ad-fields` | [How should a conversion model combine dense fields at different scales?](quality/dnn/ad-fields.md) | Log loss ↓ | Improved |
| `v2-dnn-bundle` | [Which interactions help a store recommend compatible accessories?](quality/dnn/bundle.md) | NDCG@10 ↑ | Regressed |

### Computer vision

| Task | Architecture question | Metric | Control result |
|---|---|---|---|
| `v2-vision-patch-positions` | [How should an attention model encode tiny handwriting patches?](quality/vision/patch-positions.md) | Log loss ↓ | Improved |
| `v2-vision-scan-pairs` | [How should two scans be compared to verify a digit match?](quality/vision/scan-pairs.md) | Accuracy ↑ | Starter retained |

### Tabular models

| Task | Architecture question | Metric | Control result |
|---|---|---|---|
| `v2-tabular-progression` | [What kind of nonlinear correction helps predict progression in a small cohort?](quality/tabular/progression.md) | RMSE ↓ | Starter retained |

### Set models

| Task | Architecture question | Metric | Control result |
|---|---|---|---|
| `v2-sets-batch-defect` | [Which pooling rule can flag a single bad part in an unordered batch?](quality/sets/batch-defect.md) | Accuracy ↑ | Improved |

## Performance under a quality constraint (8)

### Small language models

| Task | Architecture question | Metric | Control result |
|---|---|---|---|
| `v2-slm-indent` | [Can a compact head anticipate indentation changes?](perf/slm/indent.md) | Accuracy ↑ | Improved |
| `v2-slm-lag` | [Can a mixer recover a fixed-lag token?](perf/slm/lag.md) | Accuracy ↑ | Improved |

### Generative retrieval

| Task | Architecture question | Metric | Control result |
|---|---|---|---|
| `v2-gr-basket-compression` | [How small can a decoder for repeat grocery orders be?](perf/gr/basket-compression.md) | NDCG@10 ↑ | Improved |

### Neural ranking and ads

| Task | Architecture question | Metric | Control result |
|---|---|---|---|
| `v2-dnn-support-search` | [How compact can a code search reranker be on an unseen repository?](perf/dnn/support-search.md) | Log loss ↓ | Improved |

### Computer vision

| Task | Architecture question | Metric | Control result |
|---|---|---|---|
| `v2-vision-digit-pooling` | [How small can a digit CNN be while preserving accuracy?](perf/vision/digit-pooling.md) | Accuracy ↑ | Improved |
| `v2-vision-thumbnail` | [How can a compact decoder restore an 8×8 scan from 16 pixels?](perf/vision/thumbnail.md) | RMSE ↓ | Starter retained |

### Tabular models

| Task | Architecture question | Metric | Control result |
|---|---|---|---|
| `v2-tabular-cultivar` | [How small can a wine classifier be with thirteen chemical measurements?](perf/tabular/cultivar.md) | Accuracy ↑ | Improved |

### Time series

| Task | Architecture question | Metric | Control result |
|---|---|---|---|
| `v2-temporal-demand-cycle` | [Can a compact model forecast several points of the next demand cycle?](perf/temporal/demand-cycle.md) | RMSE ↓ | Improved |

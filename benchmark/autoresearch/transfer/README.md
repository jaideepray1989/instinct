# Transfer · AutoResearch

[All experiments](../README.md) · [Protocol](../PROTOCOL.md) · [Suite settings](../configs/suites.json) · 50 tasks

List this suite with `python -m benchmark.autoresearch list --suite transfer`.

Each question opens a task with the architecture choices, all eight trials and paired refits. These pages disclose the random control results and the [reference designs](../PROTOCOL.md#reference-designs). Use the export command for a blind session.

## Quality (41)

### Small language models

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `transfer.slm.binding` | [Can a decoder look up a value by its key?](quality/slm/binding.md) | Accuracy ↑ | Improved | 100% |
| `transfer.slm.consensus` | [Which pooling strategy estimates a weak global consensus?](quality/slm/consensus.md) | Log loss ↓ | Starter retained | 0% |
| `transfer.slm.delimiter` | [Which representation predicts how an expression closes?](quality/slm/delimiter.md) | Accuracy ↑ | Improved | 76% |
| `transfer.slm.first-last` | [Does a compact model retain both endpoints?](quality/slm/first-last.md) | Accuracy ↑ | Improved | 15% |
| `transfer.slm.induction` | [Can a prefix model continue an earlier subsequence?](quality/slm/induction.md) | Accuracy ↑ | Improved | 62% |
| `transfer.slm.order` | [Can a model recover event order without a fixed timestamp?](quality/slm/order.md) | Log loss ↓ | Improved | 100% |
| `transfer.slm.register` | [Which update should a stateful reader retain?](quality/slm/register.md) | Log loss ↓ | Improved | 74% |
| `transfer.slm.relative` | [Can a decoder follow a relative pointer?](quality/slm/relative.md) | Accuracy ↑ | Starter retained | 0% |
| `transfer.slm.repair` | [Can a decoder restore a missing token in a repeated phrase?](quality/slm/repair.md) | Accuracy ↑ | Regressed | 100% |
| `transfer.slm.routing` | [Can a small decoder switch rules based on an instruction?](quality/slm/routing.md) | Accuracy ↑ | Improved | 43% |
| `transfer.slm.suffix` | [Can a small decoder transfer identifier morphology across packages?](quality/slm/suffix.md) | Log loss ↓ | Improved | 100% |

### Generative retrieval

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `transfer.gr.cross-store` | [How can one decoder use two stores with different item codes?](quality/gr/cross-store.md) | NDCG@10 ↑ | Improved | 100% |
| `transfer.gr.intent-strength` | [Can a feed separate deliberate saves from casual views?](quality/gr/intent-strength.md) | NDCG@10 ↑ | Improved | 100% |
| `transfer.gr.query-history` | [How should a product decoder use a shopper’s category query?](quality/gr/query-history.md) | NDCG@10 ↑ | Improved | 100% |
| `transfer.gr.replay` | [Which recent podcast is a listener likely to replay?](quality/gr/replay.md) | NDCG@10 ↑ | Improved | 100% |
| `transfer.gr.tail-sizes` | [How should a fashion decoder generalize to uncommon size combinations?](quality/gr/tail-sizes.md) | NDCG@10 ↑ | Improved | 100% |
| `transfer.gr.weekly` | [Which past orders predict demand on a particular weekday?](quality/gr/weekly.md) | NDCG@10 ↑ | Improved | 100% |

### Neural ranking and ads

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `transfer.dnn.complements` | [How should a model link a basket to complementary products?](quality/dnn/complements.md) | NDCG@10 ↑ | Improved | 78% |
| `transfer.dnn.creative` | [Can a feed ranker handle unreliable image or caption embeddings?](quality/dnn/creative.md) | NDCG@10 ↑ | Improved | 100% |
| `transfer.dnn.novelty` | [How should a news ranker handle near-duplicate stories?](quality/dnn/novelty.md) | NDCG@10 ↑ | Improved | 100% |
| `transfer.dnn.price-band` | [How should a ranker represent an offer relative to a shopper’s budget?](quality/dnn/price-band.md) | NDCG@10 ↑ | Improved | 100% |
| `transfer.dnn.promotion` | [How can a product ranker generalize beyond a promotional campaign?](quality/dnn/promotion.md) | NDCG@10 ↑ | Starter retained | No practical gain |

### Computer vision

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `transfer.vision.beacon` | [How can a camera localize a light beyond the central calibration area?](quality/vision/beacon.md) | RMSE ↓ | Improved | 100% |
| `transfer.vision.canvas` | [Can a digit reader handle shifts beyond the training crop?](quality/vision/canvas.md) | Accuracy ↑ | Improved | 100% |
| `transfer.vision.exposure` | [How should a digit MLP respond to a change in scanner exposure?](quality/vision/exposure.md) | Log loss ↓ | Improved | 99% |
| `transfer.vision.fabric` | [How should a CNN recognize the direction of a finer weave?](quality/vision/fabric.md) | Log loss ↓ | Improved | 100% |
| `transfer.vision.ink-tint` | [Will a digit classifier work when ink colors change?](quality/vision/ink-tint.md) | Accuracy ↑ | Improved | 100% |
| `transfer.vision.marker-order` | [Can a reader compare markers on different scan lines?](quality/vision/marker-order.md) | Accuracy ↑ | Improved | No practical gain |
| `transfer.vision.particle-count` | [How can a particle counter generalize to denser fields?](quality/vision/particle-count.md) | RMSE ↓ | Improved | 100% |
| `transfer.vision.rotated-stamps` | [Which encoder recognizes stamps inserted at new angles?](quality/vision/rotated-stamps.md) | Accuracy ↑ | Regressed | No practical gain |
| `transfer.vision.sensor-gap` | [Which spatial context helps fill wider sensor gaps?](quality/vision/sensor-gap.md) | RMSE ↓ | Improved | 100% |

### Tabular models

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `transfer.tabular.load-coupling` | [Which feature interactions predict failures under heavier loads?](quality/tabular/load-coupling.md) | Accuracy ↑ | Improved | 100% |
| `transfer.tabular.panel-outage` | [How can a classifier handle an entire block of missing measurements?](quality/tabular/panel-outage.md) | Log loss ↓ | Regressed | No practical gain |

### Time series

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `transfer.temporal.irregular` | [How should a runoff forecast represent irregularly spaced rainfall?](quality/temporal/irregular.md) | RMSE ↓ | Improved | 100% |
| `transfer.temporal.lead-lag` | [Which instrument leads when two noisy signals track the same process?](quality/temporal/lead-lag.md) | Accuracy ↑ | Improved | 100% |
| `transfer.temporal.pulse-direction` | [How can a detector recognize a pulse regardless of when it arrives?](quality/temporal/pulse-direction.md) | Accuracy ↑ | Improved | 100% |
| `transfer.temporal.trend` | [How can a forecaster cope with changes in sensor scale and offset?](quality/temporal/trend.md) | RMSE ↓ | Improved | 100% |

### Set models

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `transfer.sets.contaminated` | [How should a sensor network estimate position when some nodes malfunction?](quality/sets/contaminated.md) | RMSE ↓ | Improved | 100% |
| `transfer.sets.duplicate` | [How can a batch inspector detect repeated samples without record IDs?](quality/sets/duplicate.md) | Accuracy ↑ | Improved | 100% |
| `transfer.sets.freight` | [How should a parcel model estimate energy for larger shipments?](quality/sets/freight.md) | RMSE ↓ | Improved | 100% |
| `transfer.sets.geometry` | [How can a point-cloud classifier identify elongated shapes in a new frame?](quality/sets/geometry.md) | Accuracy ↑ | Improved | 100% |

## Performance under a quality constraint (9)

### Small language models

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `transfer.slm.call` | [Can local syntax distinguish a call from a bare reference?](perf/slm/call.md) | Accuracy ↑ | Starter retained | No practical gain |
| `transfer.slm.frequency` | [Can a tiny model identify the most frequent symbol?](perf/slm/frequency.md) | Accuracy ↑ | Improved | 96% |
| `transfer.slm.switch` | [Can a hidden state count transitions instead of token totals?](perf/slm/switch.md) | Accuracy ↑ | Improved | 86% |

### Generative retrieval

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `transfer.gr.uneven-time` | [Can a compact decoder handle long gaps between store visits?](perf/gr/uneven-time.md) | NDCG@10 ↑ | Improved | 100% |

### Neural ranking and ads

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `transfer.dnn.feedback` | [How compactly can a recommender use both likes and dislikes?](perf/dnn/feedback.md) | NDCG@10 ↑ | Improved | 96% |
| `transfer.dnn.slate-scale` | [How can a small ranker compare scores from different markets?](perf/dnn/slate-scale.md) | NDCG@10 ↑ | Improved | 100% |

### Computer vision

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `transfer.vision.disk-mask` | [How compact can a model be when filling larger circular outlines?](perf/vision/disk-mask.md) | RMSE ↓ | Starter retained | 0% |
| `transfer.vision.grain` | [Can a small image denoiser handle stronger sensor noise?](perf/vision/grain.md) | RMSE ↓ | Starter retained | No practical gain |

### Tabular models

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `transfer.tabular.material-grades` | [How much of a strength predictor should different materials share?](perf/tabular/material-grades.md) | RMSE ↓ | Improved | 100% |

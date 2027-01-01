# Interactions · AutoResearch

[All experiments](../README.md) · [Run this suite](../RESEARCH.md#interactions) · [Scoring](../SCORING.md) · 40 quality tasks

Predict how two changes combine and measure all four combinations. A forecast is scorable when both 95% paired intervals lie inside the same effect region. The effect column reports that replicated verdict. A separate outcome compares the validation selection against its starter.

On the first reference pack, 32 of 40 selected architectures met both practical thresholds and the paired-win criterion. Of those, 32 also met the interval criterion. **32 of 40 confirmed on both packs.** These measurements describe the reference experiments.

List the tasks with `python -m benchmark.autoresearch list --suite interactions`. Give participants only exported packets.

**Forecast coverage** · 40/40 resolved. The constant additive forecast was correct on 2 of 40 resolved cases. Unresolved cases remain visible and count toward coverage. [Download contrasts, thresholds and intervals](replication.csv).

## Small language models

| Task | Architecture question | Metric | Selected model vs starter | Effect |
|---|---|---|---|---|
| `interactions.slm.byte-bigrams` | [Do bigrams add value when the last byte has a direct path?](quality/slm/byte-bigrams.md) | Log loss ↓ | Confirmed with interval support | synergy |
| `interactions.slm.call-boundary` | [Does masking padded positions change the value of a local convolution?](quality/slm/call-boundary.md) | Log loss ↓ | Below confirmation criteria | additive |
| `interactions.slm.closure-context` | [Can maximum pooling preserve local cues for closing brackets?](quality/slm/closure-context.md) | Log loss ↓ | Confirmed with interval support | synergy |
| `interactions.slm.indent-layout` | [Do absolute positions help max pooling anticipate indentation?](quality/slm/indent-layout.md) | Log loss ↓ | Confirmed with interval support | synergy |
| `interactions.slm.key-alignment` | [Does query matching require a shifted value stream?](quality/slm/key-alignment.md) | Log loss ↓ | Confirmed with interval support | synergy |
| `interactions.slm.marker-values` | [Can token salience and a one-step value shift work together?](quality/slm/marker-values.md) | Log loss ↓ | Confirmed with interval support | synergy |
| `interactions.slm.suffix-gates` | [Can per-character gates improve an endpoint-conditioned spelling model?](quality/slm/suffix-gates.md) | Log loss ↓ | Confirmed with interval support | antagonism |
| `interactions.slm.token-mixture` | [Does a last-token skip complement a recency bias?](quality/slm/token-mixture.md) | Log loss ↓ | Confirmed with interval support | antagonism |

## Generative retrieval

| Task | Architecture question | Metric | Selected model vs starter | Effect |
|---|---|---|---|---|
| `interactions.gr.age-encoding` | [Does a learned clock add value after time decay?](quality/gr/age-encoding.md) | NDCG@10 ↑ | Confirmed with interval support | synergy |
| `interactions.gr.calendar-scale` | [Should calendar-weighted grocery histories have fixed norm?](quality/gr/calendar-scale.md) | NDCG@10 ↑ | Confirmed with interval support | antagonism |
| `interactions.gr.lesson-transfer` | [Does a last-event skip help transfer lesson transitions across subjects?](quality/gr/lesson-transfer.md) | NDCG@10 ↑ | Confirmed with interval support | antagonism |
| `interactions.gr.query-paths` | [Should a product query enter both history selection and the decoder?](quality/gr/query-paths.md) | NDCG@10 ↑ | Confirmed with interval support | antagonism |
| `interactions.gr.save-transfer` | [Can shared slot features benefit from a save-weighted history?](quality/gr/save-transfer.md) | NDCG@10 ↑ | Confirmed with interval support | antagonism |
| `interactions.gr.session-tail` | [Does a learned event gate still help inside a short listening window?](quality/gr/session-tail.md) | NDCG@10 ↑ | Confirmed with interval support | antagonism |

## Neural ranking and ads

| Task | Architecture question | Metric | Selected model vs starter | Effect |
|---|---|---|---|---|
| `interactions.dnn.accessory-metrics` | [Do coordinate products complement absolute compatibility gaps?](quality/dnn/accessory-metrics.md) | NDCG@10 ↑ | Confirmed with interval support | synergy |
| `interactions.dnn.budget-threshold` | [Should a hotel ranker measure excess cost in budget-relative units?](quality/dnn/budget-threshold.md) | NDCG@10 ↑ | Confirmed with interval support | antagonism |
| `interactions.dnn.market-calibration` | [Does centering recommendation scores change the benefit of rescaling them?](quality/dnn/market-calibration.md) | NDCG@10 ↑ | Confirmed with interval support | synergy |
| `interactions.dnn.media-routing` | [Should a reliability gate precede viewer–media feature products?](quality/dnn/media-routing.md) | NDCG@10 ↑ | Confirmed with interval support | synergy |
| `interactions.dnn.playbook-scale` | [Does per-query channel normalization make a linear playbook ranker competitive?](quality/dnn/playbook-scale.md) | Log loss ↓ | Confirmed with interval support | antagonism |
| `interactions.dnn.story-density` | [Does story density help more when each hidden feature is compared with its slate maximum?](quality/dnn/story-density.md) | NDCG@10 ↑ | Confirmed with interval support | antagonism |

## Computer vision

| Task | Architecture question | Metric | Selected model vs starter | Effect |
|---|---|---|---|---|
| `interactions.vision.canvas-borders` | [Can global pooling mitigate the effect of reflected canvas borders?](quality/vision/canvas-borders.md) | Log loss ↓ | Below confirmation criteria | additive |
| `interactions.vision.digit-matching` | [Does tower normalization change the value of a symmetric pair comparison?](quality/vision/digit-matching.md) | Log loss ↓ | Confirmed with interval support | antagonism |
| `interactions.vision.exposure-norms` | [Should a digit CNN normalize both the scan and its first feature maps?](quality/vision/exposure-norms.md) | Log loss ↓ | Confirmed with interval support | antagonism |
| `interactions.vision.gap-receptive-field` | [Does explicit mask encoding help a dilated inpainting network?](quality/vision/gap-receptive-field.md) | RMSE ↓ | Starter retained | antagonism |
| `interactions.vision.ink-channels` | [Does channel recalibration depend on color information?](quality/vision/ink-channels.md) | Log loss ↓ | Starter retained | antagonism |
| `interactions.vision.noise-threshold` | [Is soft thresholding more useful when predicting an image correction?](quality/vision/noise-threshold.md) | RMSE ↓ | Below confirmation criteria | synergy |
| `interactions.vision.stroke-pooling` | [Do peak stroke features benefit from a shortcut around the second convolution?](quality/vision/stroke-pooling.md) | Log loss ↓ | Confirmed with interval support | antagonism |
| `interactions.vision.thumbnail-detail` | [Does bilinear upsampling reduce the work of a residual image decoder?](quality/vision/thumbnail-detail.md) | RMSE ↓ | Confirmed with interval support | synergy |

## Tabular models

| Task | Architecture question | Metric | Selected model vs starter | Effect |
|---|---|---|---|---|
| `interactions.tabular.assay-curvature` | [Can signed logarithms stabilize quadratic assay features?](quality/tabular/assay-curvature.md) | RMSE ↓ | Starter retained | synergy |
| `interactions.tabular.assay-modulation` | [Does normalization help assay-dependent gating in a small cultivar classifier?](quality/tabular/assay-modulation.md) | Log loss ↓ | Confirmed with interval support | antagonism |
| `interactions.tabular.panel-coverage` | [Should coverage scaling also apply to learned missing values?](quality/tabular/panel-coverage.md) | Log loss ↓ | Confirmed with interval support | antagonism |
| `interactions.tabular.progression-residual` | [Does a direct linear path complement a saturating progression model?](quality/tabular/progression-residual.md) | RMSE ↓ | Below confirmation criteria | synergy |

## Time series

| Task | Architecture question | Metric | Selected model vs starter | Effect |
|---|---|---|---|---|
| `interactions.temporal.increment-forecast` | [Can a level shortcut recover the information discarded by differencing?](quality/temporal/increment-forecast.md) | RMSE ↓ | Confirmed with interval support | synergy |
| `interactions.temporal.lag-calibration` | [How does per-channel normalization affect lagged multiplicative features?](quality/temporal/lag-calibration.md) | Log loss ↓ | Confirmed with interval support | antagonism |
| `interactions.temporal.phase-forecast` | [Should a phase-averaged demand forecast be anchored to the last cycle?](quality/temporal/phase-forecast.md) | RMSE ↓ | Starter retained | synergy |
| `interactions.temporal.pulse-spacing` | [Does wider filter spacing improve peak-based pulse classification?](quality/temporal/pulse-spacing.md) | Log loss ↓ | Confirmed with interval support | antagonism |

## Set models

| Task | Architecture question | Metric | Selected model vs starter | Effect |
|---|---|---|---|---|
| `interactions.sets.bag-proportions` | [Should scan contrast and intensity norm both be standardized?](quality/sets/bag-proportions.md) | RMSE ↓ | Confirmed with interval support | antagonism |
| `interactions.sets.batch-aggregation` | [Can element gates protect extreme pooling against noisy measurements?](quality/sets/batch-aggregation.md) | Log loss ↓ | Confirmed with interval support | antagonism |
| `interactions.sets.cloud-origin` | [Does centering help a radial feature separate elongated from round clouds?](quality/sets/cloud-origin.md) | Log loss ↓ | Confirmed with interval support | synergy |
| `interactions.sets.robust-location` | [Should a bounded sensor encoder estimate offsets from the coordinate median?](quality/sets/robust-location.md) | RMSE ↓ | Confirmed with interval support | antagonism |

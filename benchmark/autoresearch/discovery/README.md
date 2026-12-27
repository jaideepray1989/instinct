# Discovery · AutoResearch

[All experiments](../README.md) · [Run this suite](../RESEARCH.md#discovery) · [Scoring](../SCORING.md) · 50 quality tasks

Design a trainable architecture without preset options. Each case shows a reviewed example, including failures to transfer.

On the first reference pack, 50 of 50 selected architectures met both practical thresholds and the paired-win criterion. Of those, 43 also met the interval criterion. **49 of 50 confirmed on both packs.** These measurements describe the reference experiments.

List the tasks with `python -m benchmark.autoresearch list --suite discovery`. Give participants only exported packets.

## Small language models

| Task | Architecture question | Metric | Selected model vs starter |
|---|---|---|---|
| `discovery.slm.call-or-index` | [Parenthesis or square bracket?](quality/slm/call-or-index.md) | Log loss ↓ | Confirmed with interval support |
| `discovery.slm.letter-case` | [Capitalization in code and prose](quality/slm/letter-case.md) | Log loss ↓ | Confirmed |
| `discovery.slm.line-wrap` | [Continue the line or break it?](quality/slm/line-wrap.md) | Log loss ↓ | Confirmed with interval support |
| `discovery.slm.list-boundary` | [Separator or block opener?](quality/slm/list-boundary.md) | Log loss ↓ | Confirmed with interval support |
| `discovery.slm.literal-style` | [Single or double quote?](quality/slm/literal-style.md) | Log loss ↓ | Confirmed |
| `discovery.slm.member-access` | [Member separator or name continuation?](quality/slm/member-access.md) | Log loss ↓ | Confirmed with interval support |
| `discovery.slm.operator-end` | [Assignment or expression close?](quality/slm/operator-end.md) | Log loss ↓ | Confirmed with interval support |

## Generative retrieval

| Task | Architecture question | Metric | Selected model vs starter |
|---|---|---|---|
| `discovery.gr.comeback` | [Retrieving older choices within a category](quality/gr/comeback.md) | NDCG@10 ↑ | Confirmed with interval support |
| `discovery.gr.coupled-signals` | [When engagement changes the meaning of a rating](quality/gr/coupled-signals.md) | NDCG@10 ↑ | Confirmed with interval support |
| `discovery.gr.follow-through` | [Inferring downstream interest](quality/gr/follow-through.md) | NDCG@10 ↑ | Confirmed with interval support |
| `discovery.gr.intent-blend` | [Combining complementary intents](quality/gr/intent-blend.md) | NDCG@10 ↑ | Confirmed with interval support |
| `discovery.gr.organic-click` | [Correcting exposure in repeat consumption](quality/gr/organic-click.md) | NDCG@10 ↑ | Confirmed with interval support |
| `discovery.gr.price-fit` | [Reorders with a preferred price range](quality/gr/price-fit.md) | NDCG@10 ↑ | Confirmed with interval support |
| `discovery.gr.return-window` | [Revisiting items after a session](quality/gr/return-window.md) | NDCG@10 ↑ | Confirmed with interval support |

## Neural ranking and ads

| Task | Architecture question | Metric | Selected model vs starter |
|---|---|---|---|
| `discovery.dnn.catalog-center` | [Choosing a representative option](quality/dnn/catalog-center.md) | NDCG@10 ↑ | Confirmed with interval support |
| `discovery.dnn.compatibility` | [Matching latent preferences](quality/dnn/compatibility.md) | NDCG@10 ↑ | Confirmed with interval support |
| `discovery.dnn.distinctiveness` | [Standing out in a crowded slate](quality/dnn/distinctiveness.md) | NDCG@10 ↑ | Confirmed with interval support |
| `discovery.dnn.scarcity` | [Ranking options with rare strengths](quality/dnn/scarcity.md) | NDCG@10 ↑ | Confirmed with interval support |
| `discovery.dnn.specialist` | [Retrieving specialists for multi-interest queries](quality/dnn/specialist.md) | NDCG@10 ↑ | Confirmed with interval support |
| `discovery.dnn.substitutes` | [Finding substitutes with similar attributes](quality/dnn/substitutes.md) | NDCG@10 ↑ | Confirmed with interval support |
| `discovery.dnn.veto` | [Ranking with multiple requirements](quality/dnn/veto.md) | NDCG@10 ↑ | Confirmed |

## Computer vision

| Task | Architecture question | Metric | Selected model vs starter |
|---|---|---|---|
| `discovery.vision.contrast` | [Stabilizing variable illumination](quality/vision/contrast.md) | RMSE ↓ | Confirmed with interval support |
| `discovery.vision.horizontal-blur` | [Correcting directional motion blur](quality/vision/horizontal-blur.md) | RMSE ↓ | Confirmed with interval support |
| `discovery.vision.interlace` | [Reconstructing interlaced scans](quality/vision/interlace.md) | RMSE ↓ | Confirmed with interval support |
| `discovery.vision.line-art` | [Tracing the boundary of ink strokes](quality/vision/line-art.md) | RMSE ↓ | Confirmed |
| `discovery.vision.multiple-exposure` | [Fusing noisy exposures](quality/vision/multiple-exposure.md) | RMSE ↓ | Confirmed with interval support |
| `discovery.vision.occluded` | [Spatial completion using a validity map](quality/vision/occluded.md) | RMSE ↓ | Confirmed with interval support |
| `discovery.vision.salt` | [Removing impulse corruption](quality/vision/salt.md) | RMSE ↓ | Confirmed with interval support |
| `discovery.vision.upsample` | [Recovering fine detail from block averages](quality/vision/upsample.md) | RMSE ↓ | Confirmed with interval support |

## Tabular models

| Task | Architecture question | Metric | Selected model vs starter |
|---|---|---|---|
| `discovery.tabular.load-zone` | [Operating regimes with separate transfer functions](quality/tabular/load-zone.md) | RMSE ↓ | Confirmed with interval support |
| `discovery.tabular.normalized-load` | [Scale-adjusted resource demand](quality/tabular/normalized-load.md) | RMSE ↓ | Confirmed with interval support |
| `discovery.tabular.panel-match` | [Coupled panels with opposing effects](quality/tabular/panel-match.md) | RMSE ↓ | Confirmed with interval support |
| `discovery.tabular.phase-lock` | [Periodic actuator response](quality/tabular/phase-lock.md) | RMSE ↓ | Confirmed with interval support |
| `discovery.tabular.relative-order` | [Relative calibration drift](quality/tabular/relative-order.md) | RMSE ↓ | Confirmed with interval support |
| `discovery.tabular.risk-band` | [Exposure inside a narrow band](quality/tabular/risk-band.md) | RMSE ↓ | Confirmed with interval support |
| `discovery.tabular.shared-response` | [Calibrating repeated sensing elements](quality/tabular/shared-response.md) | RMSE ↓ | Confirmed with interval support |

## Time series

| Task | Architecture question | Metric | Selected model vs starter |
|---|---|---|---|
| `discovery.temporal.burst-count` | [Oscillation rate from short traces](quality/temporal/burst-count.md) | RMSE ↓ | Confirmed with interval support |
| `discovery.temporal.cycle-extremes` | [Intensity across machine cycles](quality/temporal/cycle-extremes.md) | RMSE ↓ | Confirmed with interval support |
| `discovery.temporal.delayed-response` | [Lagged propagation between channels](quality/temporal/delayed-response.md) | RMSE ↓ | Confirmed |
| `discovery.temporal.energy-decay` | [Estimating residual energy](quality/temporal/energy-decay.md) | RMSE ↓ | Confirmed with interval support |
| `discovery.temporal.resonance` | [Phase-robust vibration monitoring](quality/temporal/resonance.md) | RMSE ↓ | Confirmed with interval support |
| `discovery.temporal.running-record` | [Persistence of record values](quality/temporal/running-record.md) | RMSE ↓ | Confirmed with interval support |
| `discovery.temporal.shock` | [Transient surge detection](quality/temporal/shock.md) | RMSE ↓ | Confirmed with interval support |

## Set models

| Task | Architecture question | Metric | Selected model vs starter |
|---|---|---|---|
| `discovery.sets.consensus` | [Confidence-aware sensor fusion](quality/sets/consensus.md) | RMSE ↓ | Confirmed with interval support |
| `discovery.sets.dispersion` | [Detecting disagreement](quality/sets/dispersion.md) | RMSE ↓ | Confirmed |
| `discovery.sets.gradient` | [Spatial trend estimation](quality/sets/gradient.md) | RMSE ↓ | Confirmed with interval support |
| `discovery.sets.locality` | [Consensus in densely sampled regions](quality/sets/locality.md) | RMSE ↓ | Confirmed with interval support |
| `discovery.sets.outlier-rejection` | [Robust central tendency](quality/sets/outlier-rejection.md) | RMSE ↓ | Confirmed with interval support |
| `discovery.sets.peak-load` | [Peak load across sensors](quality/sets/peak-load.md) | RMSE ↓ | Confirmed |
| `discovery.sets.range` | [Excursion of a distributed signal](quality/sets/range.md) | RMSE ↓ | Confirmed with interval support |

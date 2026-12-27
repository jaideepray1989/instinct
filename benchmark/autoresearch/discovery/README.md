# Discovery · AutoResearch

[Run an experiment](../RESEARCH.md#discovery) · [Hard scoring](../SCORING.md#hard-discovery) · [Calibration protocol](../DISCOVERY.md) · [Machine-readable results](../results/discovery-hard/summary.json)

Design an original PyTorch model that beats a strong incumbent on validation and two held-out workloads. Every task starts with a two-trial history, leaving six architecture edits. Use the exported packet for a blind attempt. These pages contain measured solutions.

## How difficult is it?

The same frozen Astra High submissions were evaluated against both the original starter and the new incumbent on identical fresh packs. Each workflow submitted two models per task. These are calibration results for existing designs. A participant who sees the stronger starting point and spends all six edits can take a different approach.

| Workflow | Classic | Stronger incumbent only | Hard | Hard with interval support | Severe regressions | Mean hard points |
|---|---:|---:|---:|---:|---:|---:|
| Independent | 48/50 | 16/50 | 14/50 | 4/50 | 1 | +1.60 |
| Memory expansion and review | 47/50 | 17/50 | 15/50 | 5/50 | 2 | -2.15 |

The middle comparison keeps the classic scoring rules and changes only the model to beat. Hard scoring adds larger minimum gains and a veto for severe regressions.

## Tasks

A check mark means the same design passed on validation and both test packs. Points measure the percentage of remaining error removed on the worse pack. A severe regression on any held-out refit scores −100.

### Small language models

| Task | Metric | Incumbent validation | Independent | Expanded |
|---|---|---:|---:|---:|
| [`discovery.slm.call-or-index`](quality/slm/call-or-index.md) | Log loss ↓ | 0.575661 | -0.32 | -0.32 |
| [`discovery.slm.letter-case`](quality/slm/letter-case.md) | Log loss ↓ | 0.220144 | +11.65 ✓ | -27.57 |
| [`discovery.slm.line-wrap`](quality/slm/line-wrap.md) | Log loss ↓ | 0.343358 | -3.87 | -3.87 |
| [`discovery.slm.list-boundary`](quality/slm/list-boundary.md) | Log loss ↓ | 0.243692 | -17.99 | -17.99 |
| [`discovery.slm.literal-style`](quality/slm/literal-style.md) | Log loss ↓ | 0.289308 | -32.20 | -32.20 |
| [`discovery.slm.member-access`](quality/slm/member-access.md) | Log loss ↓ | 0.296359 | -0.13 | -0.13 |
| [`discovery.slm.operator-end`](quality/slm/operator-end.md) | Log loss ↓ | 0.277485 | +12.52 ✓ | +12.52 ✓ |

### Generative retrieval

| Task | Metric | Incumbent validation | Independent | Expanded |
|---|---|---:|---:|---:|
| [`discovery.gr.comeback`](quality/gr/comeback.md) | NDCG@10 ↑ | 0.876449 | +0.75 | +1.41 |
| [`discovery.gr.coupled-signals`](quality/gr/coupled-signals.md) | NDCG@10 ↑ | 0.862005 | -1.89 | -1.89 |
| [`discovery.gr.follow-through`](quality/gr/follow-through.md) | NDCG@10 ↑ | 0.856193 | -0.57 | +0.52 |
| [`discovery.gr.intent-blend`](quality/gr/intent-blend.md) | NDCG@10 ↑ | 0.847179 | +0.04 | +0.04 |
| [`discovery.gr.organic-click`](quality/gr/organic-click.md) | NDCG@10 ↑ | 0.885286 | -7.86 | -7.86 |
| [`discovery.gr.price-fit`](quality/gr/price-fit.md) | NDCG@10 ↑ | 0.885178 | +2.27 | +2.27 |
| [`discovery.gr.return-window`](quality/gr/return-window.md) | NDCG@10 ↑ | 0.902342 | +0.93 | +0.93 |

### Neural ranking and ads

| Task | Metric | Incumbent validation | Independent | Expanded |
|---|---|---:|---:|---:|
| [`discovery.dnn.catalog-center`](quality/dnn/catalog-center.md) | NDCG@10 ↑ | 0.774222 | +0.07 | +0.07 |
| [`discovery.dnn.compatibility`](quality/dnn/compatibility.md) | NDCG@10 ↑ | 0.972872 | +28.84 | +6.57 |
| [`discovery.dnn.distinctiveness`](quality/dnn/distinctiveness.md) | NDCG@10 ↑ | 0.933677 | -6.58 | -6.58 |
| [`discovery.dnn.scarcity`](quality/dnn/scarcity.md) | NDCG@10 ↑ | 0.811037 | -0.07 | -0.07 |
| [`discovery.dnn.specialist`](quality/dnn/specialist.md) | NDCG@10 ↑ | 0.949993 | -6.11 | -6.11 |
| [`discovery.dnn.substitutes`](quality/dnn/substitutes.md) | NDCG@10 ↑ | 0.950712 | +5.17 | +5.17 |
| [`discovery.dnn.veto`](quality/dnn/veto.md) | NDCG@10 ↑ | 0.927168 | +0.50 | +0.50 |

### Computer vision

| Task | Metric | Incumbent validation | Independent | Expanded |
|---|---|---:|---:|---:|
| [`discovery.vision.contrast`](quality/vision/contrast.md) | RMSE ↓ | 0.00719773 | +28.61 | +0.62 |
| [`discovery.vision.horizontal-blur`](quality/vision/horizontal-blur.md) | RMSE ↓ | 0.0416628 | -11.38 | -25.29 |
| [`discovery.vision.interlace`](quality/vision/interlace.md) | RMSE ↓ | 0.113323 | +1.50 | -3.50 |
| [`discovery.vision.line-art`](quality/vision/line-art.md) | RMSE ↓ | 0.0720636 | +9.86 ✓ | +9.86 ✓ |
| [`discovery.vision.multiple-exposure`](quality/vision/multiple-exposure.md) | RMSE ↓ | 0.117404 | +8.07 ✓ | +5.69 ✓ |
| [`discovery.vision.occluded`](quality/vision/occluded.md) | RMSE ↓ | 0.100352 | +74.20 ✓ | +74.20 ✓ |
| [`discovery.vision.salt`](quality/vision/salt.md) | RMSE ↓ | 0.133834 | +18.87 | -100.00 |
| [`discovery.vision.upsample`](quality/vision/upsample.md) | RMSE ↓ | 0.151813 | -1.89 | -1.89 |

### Tabular models

| Task | Metric | Incumbent validation | Independent | Expanded |
|---|---|---:|---:|---:|
| [`discovery.tabular.load-zone`](quality/tabular/load-zone.md) | RMSE ↓ | 0.193151 | -33.17 | +3.39 ✓ |
| [`discovery.tabular.normalized-load`](quality/tabular/normalized-load.md) | RMSE ↓ | 0.0660336 | -8.77 | +28.71 ✓ |
| [`discovery.tabular.panel-match`](quality/tabular/panel-match.md) | RMSE ↓ | 0.0382848 | -12.45 | -12.45 |
| [`discovery.tabular.phase-lock`](quality/tabular/phase-lock.md) | RMSE ↓ | 0.048994 | -3.16 | -13.50 |
| [`discovery.tabular.relative-order`](quality/tabular/relative-order.md) | RMSE ↓ | 0.049022 | +20.54 ✓ | +20.54 ✓ |
| [`discovery.tabular.risk-band`](quality/tabular/risk-band.md) | RMSE ↓ | 0.0561839 | -19.63 | -19.63 |
| [`discovery.tabular.shared-response`](quality/tabular/shared-response.md) | RMSE ↓ | 0.190373 | +30.70 ✓ | +30.70 ✓ |

### Time series

| Task | Metric | Incumbent validation | Independent | Expanded |
|---|---|---:|---:|---:|
| [`discovery.temporal.burst-count`](quality/temporal/burst-count.md) | RMSE ↓ | 0.0396174 | -100.00 | -100.00 |
| [`discovery.temporal.cycle-extremes`](quality/temporal/cycle-extremes.md) | RMSE ↓ | 0.0475788 | +29.07 ✓ | +29.07 ✓ |
| [`discovery.temporal.delayed-response`](quality/temporal/delayed-response.md) | RMSE ↓ | 0.0400593 | +16.20 ✓ | +16.20 ✓ |
| [`discovery.temporal.energy-decay`](quality/temporal/energy-decay.md) | RMSE ↓ | 0.0466658 | -28.80 | -28.80 |
| [`discovery.temporal.resonance`](quality/temporal/resonance.md) | RMSE ↓ | 0.0566636 | +11.68 ✓ | +11.68 ✓ |
| [`discovery.temporal.running-record`](quality/temporal/running-record.md) | RMSE ↓ | 0.0387204 | +12.92 ✓ | +12.92 ✓ |
| [`discovery.temporal.shock`](quality/temporal/shock.md) | RMSE ↓ | 0.0562936 | +34.77 ✓ | +34.77 ✓ |

### Set models

| Task | Metric | Incumbent validation | Independent | Expanded |
|---|---|---:|---:|---:|
| [`discovery.sets.consensus`](quality/sets/consensus.md) | RMSE ↓ | 0.0359377 | -0.93 | -0.93 |
| [`discovery.sets.dispersion`](quality/sets/dispersion.md) | RMSE ↓ | 0.0389532 | +14.01 ✓ | +14.01 ✓ |
| [`discovery.sets.gradient`](quality/sets/gradient.md) | RMSE ↓ | 0.0351934 | +1.34 | +1.34 |
| [`discovery.sets.locality`](quality/sets/locality.md) | RMSE ↓ | 0.0349227 | -8.02 | -8.02 |
| [`discovery.sets.outlier-rejection`](quality/sets/outlier-rejection.md) | RMSE ↓ | 0.0346106 | -2.35 | -23.52 |
| [`discovery.sets.peak-load`](quality/sets/peak-load.md) | RMSE ↓ | 0.0374297 | -2.41 | -5.00 |
| [`discovery.sets.range`](quality/sets/range.md) | RMSE ↓ | 0.0439911 | +15.71 ✓ | +15.71 ✓ |

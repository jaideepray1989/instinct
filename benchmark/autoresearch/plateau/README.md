# Plateau · AutoResearch

[All experiments](../README.md) · [Protocol](../PROTOCOL.md) · [Suite settings](../configs/suites.json) · 30 tasks

List this suite with `python -m benchmark.autoresearch list --suite plateau`.

Each question opens a task with the architecture choices, all eight trials and paired refits. These pages disclose the random control results and the [reference designs](../PROTOCOL.md#reference-designs). Use the export command for a blind session.

## Two ways to run each task

Start with the baseline and try seven edits, or use a fixed stalled history and choose four more. Each grid contains 108 or 144 configurations. Unused validation gains were screened under the original starter-only rules. The researcher decides whether a change will transfer. The control results below start from scratch.

For a blind handoff, use `export TASK DIRECTORY --plateau`. The evaluator runs `start TASK RUN --plateau` and keeps the test pack private. [Walkthrough](../README.md#resume-a-stalled-search) · [Screening rules](../PROTOCOL.md#plateau-starts) · [Compare researchers](../README.md#compare-two-plateau-runs)

## Quality (24)

### Small language models

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `plateau.slm.agreement` | [Can the decoder resist intervening noun phrases?](quality/slm/agreement.md) | Log loss ↓ | Improved | 99% |
| `plateau.slm.dialect` | [How long should a decoder trust a local dialect?](quality/slm/dialect.md) | Log loss ↓ | Regressed | 0% |
| `plateau.slm.operator` | [Which operator family follows a code prefix?](quality/slm/operator.md) | Log loss ↓ | Improved | 98% |
| `plateau.slm.statement` | [What kind of statement follows a line boundary?](quality/slm/statement.md) | Log loss ↓ | Improved | 82% |

### Generative retrieval

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `plateau.gr.accessory` | [Can a decoder distinguish purchases from gift browsing?](quality/gr/accessory.md) | NDCG@10 ↑ | Improved | 91% |
| `plateau.gr.alternation` | [Which content stream will resume after a channel switch?](quality/gr/alternation.md) | NDCG@10 ↑ | Improved | 95% |
| `plateau.gr.dislikes` | [Can the next-item model exploit explicit negative feedback?](quality/gr/dislikes.md) | NDCG@10 ↑ | Improved | 99% |
| `plateau.gr.refill` | [Which item is approaching its replacement interval?](quality/gr/refill.md) | NDCG@10 ↑ | Improved | 98% |

### Neural ranking and ads

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `plateau.dnn.ad-wearout` | [When does another impression stop producing clicks?](quality/dnn/ad-wearout.md) | Log loss ↓ | Improved | 0% |
| `plateau.dnn.appointments` | [Can a booking ranker transfer across midnight?](quality/dnn/appointments.md) | NDCG@10 ↑ | Improved | 91% |
| `plateau.dnn.dispatch` | [Which representation transfers across city districts?](quality/dnn/dispatch.md) | NDCG@10 ↑ | Improved | 100% |
| `plateau.dnn.seller-trust` | [How should a recommender trade rating quality against sample size?](quality/dnn/seller-trust.md) | Log loss ↓ | Improved | 100% |

### Computer vision

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `plateau.vision.film-pits` | [Which features separate small surface pits from uneven illumination?](quality/vision/film-pits.md) | RMSE ↓ | Improved | 0% |
| `plateau.vision.optical-flow` | [Can a small camera recover motion in poor light?](quality/vision/optical-flow.md) | Log loss ↓ | Improved | No practical gain |
| `plateau.vision.scanner-bands` | [How should two scanners with independent banding errors be fused?](quality/vision/scanner-bands.md) | RMSE ↓ | Starter retained | 0% |
| `plateau.vision.slanted-writing` | [Which spatial features survive a change in handwriting slant?](quality/vision/slanted-writing.md) | Log loss ↓ | Improved | 100% |

### Tabular models

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `plateau.tabular.assay-alcohol` | [Can secondary assays substitute for a missing alcohol assay?](quality/tabular/assay-alcohol.md) | RMSE ↓ | Starter retained | No practical gain |
| `plateau.tabular.clock-rate` | [Which representation transfers across a pricing schedule?](quality/tabular/clock-rate.md) | Log loss ↓ | Improved | 100% |

### Time series

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `plateau.temporal.coupling-switch` | [Did two instruments become more or less coupled?](quality/temporal/coupling-switch.md) | Log loss ↓ | Improved | 72% |
| `plateau.temporal.queue-depth` | [How much work remains when spare capacity expires?](quality/temporal/queue-depth.md) | RMSE ↓ | Improved | 78% |
| `plateau.temporal.rotor-band` | [Which resonance band dominates the vibration trace?](quality/temporal/rotor-band.md) | Log loss ↓ | Improved | 78% |

### Set models

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `plateau.sets.clearance` | [Can a neural model estimate collision risk for a cluster of vehicles?](quality/sets/clearance.md) | RMSE ↓ | Improved | 81% |
| `plateau.sets.clearing-price` | [What price clears an unordered supply auction?](quality/sets/clearing-price.md) | RMSE ↓ | Improved | 80% |
| `plateau.sets.digit-share` | [Can a bag-level regressor learn the fraction of high digits?](quality/sets/digit-share.md) | RMSE ↓ | Improved | 84% |

## Performance under a quality constraint (6)

### Small language models

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `plateau.slm.dialogue` | [How compact can a decoder for a shared conversation be?](perf/slm/dialogue.md) | Log loss ↓ | Improved | 82% |

### Generative retrieval

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `plateau.gr.household` | [How small can a shared television recommender be?](perf/gr/household.md) | NDCG@10 ↑ | Improved | 61% |

### Neural ranking and ads

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `plateau.dnn.lesson-fit` | [How small can an adaptive practice recommender be?](perf/dnn/lesson-fit.md) | NDCG@10 ↑ | Improved | 93% |

### Computer vision

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `plateau.vision.dye-unmixing` | [How compact can a two-dye microscopy decoder be?](perf/vision/dye-unmixing.md) | RMSE ↓ | Starter retained | No practical gain |

### Tabular models

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `plateau.tabular.dual-gauge` | [Which compact network can reconcile two disagreeing gauges?](perf/tabular/dual-gauge.md) | RMSE ↓ | Improved | 18% |

### Time series

| Task | Architecture question | Metric | Control result | Share of reference gain |
|---|---|---|---|---:|
| `plateau.temporal.motor-inertia` | [Can a compact controller predict motor speed after a control hold?](perf/temporal/motor-inertia.md) | RMSE ↓ | Improved | 98% |

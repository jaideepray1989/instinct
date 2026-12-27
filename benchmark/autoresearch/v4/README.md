# V4 · Plateau

[All experiments](../README.md) · [Protocol](../PROTOCOL.md) · 30 tasks

Each question opens a task with the architecture choices, all eight trials and paired refits. These pages disclose the random control results. Use the export command for a blind session.

## Two ways to run each task

Start with the baseline and try seven edits, or use a fixed stalled history and choose four more. Each grid contains 108 or 144 configurations. Every history has an unused validation improvement. The researcher decides whether a change will transfer. The control results below start from scratch.

For a blind handoff, use `export TASK DIRECTORY --plateau`. The evaluator runs `start TASK RUN --plateau` and keeps the test pack private. [Walkthrough](../README.md#resume-a-stalled-search) · [Screening rules](../PROTOCOL.md#v4-plateau-starts) · [Compare researchers](../README.md#compare-two-plateau-runs)

## Quality (24)

### Small language models

| Task | Architecture question | Metric | Control result |
|---|---|---|---|
| `v4-slm-agreement` | [Can the decoder resist intervening noun phrases?](quality/slm/agreement.md) | Log loss ↓ | Improved |
| `v4-slm-dialect` | [How long should a decoder trust a local dialect?](quality/slm/dialect.md) | Log loss ↓ | Regressed |
| `v4-slm-operator` | [Which operator family follows a code prefix?](quality/slm/operator.md) | Log loss ↓ | Improved |
| `v4-slm-statement` | [What kind of statement follows a line boundary?](quality/slm/statement.md) | Log loss ↓ | Improved |

### Generative retrieval

| Task | Architecture question | Metric | Control result |
|---|---|---|---|
| `v4-gr-accessory` | [Can a decoder distinguish purchases from gift browsing?](quality/gr/accessory.md) | NDCG@10 ↑ | Improved |
| `v4-gr-alternation` | [Which content stream will resume after a channel switch?](quality/gr/alternation.md) | NDCG@10 ↑ | Improved |
| `v4-gr-dislikes` | [Can the next-item model exploit explicit negative feedback?](quality/gr/dislikes.md) | NDCG@10 ↑ | Improved |
| `v4-gr-refill` | [Which item is approaching its replacement interval?](quality/gr/refill.md) | NDCG@10 ↑ | Improved |

### Neural ranking and ads

| Task | Architecture question | Metric | Control result |
|---|---|---|---|
| `v4-dnn-ad-wearout` | [When does another impression stop producing clicks?](quality/dnn/ad-wearout.md) | Log loss ↓ | Improved |
| `v4-dnn-appointments` | [Can a booking ranker transfer across midnight?](quality/dnn/appointments.md) | NDCG@10 ↑ | Improved |
| `v4-dnn-dispatch` | [Which representation transfers across city districts?](quality/dnn/dispatch.md) | NDCG@10 ↑ | Improved |
| `v4-dnn-seller-trust` | [How should a recommender trade rating quality against sample size?](quality/dnn/seller-trust.md) | Log loss ↓ | Improved |

### Computer vision

| Task | Architecture question | Metric | Control result |
|---|---|---|---|
| `v4-vision-film-pits` | [Which features separate small surface pits from uneven illumination?](quality/vision/film-pits.md) | RMSE ↓ | Improved |
| `v4-vision-optical-flow` | [Can a small camera recover motion in poor light?](quality/vision/optical-flow.md) | Log loss ↓ | Improved |
| `v4-vision-scanner-bands` | [How should two scanners with independent banding errors be fused?](quality/vision/scanner-bands.md) | RMSE ↓ | Starter retained |
| `v4-vision-slanted-writing` | [Which spatial features survive a change in handwriting slant?](quality/vision/slanted-writing.md) | Log loss ↓ | Improved |

### Tabular models

| Task | Architecture question | Metric | Control result |
|---|---|---|---|
| `v4-tabular-assay-alcohol` | [Can secondary assays substitute for a missing alcohol assay?](quality/tabular/assay-alcohol.md) | RMSE ↓ | Starter retained |
| `v4-tabular-clock-rate` | [Which representation transfers across a pricing schedule?](quality/tabular/clock-rate.md) | Log loss ↓ | Improved |

### Time series

| Task | Architecture question | Metric | Control result |
|---|---|---|---|
| `v4-temporal-coupling-switch` | [Did two instruments become more or less coupled?](quality/temporal/coupling-switch.md) | Log loss ↓ | Improved |
| `v4-temporal-queue-depth` | [How much work remains when spare capacity expires?](quality/temporal/queue-depth.md) | RMSE ↓ | Improved |
| `v4-temporal-rotor-band` | [Which resonance band dominates the vibration trace?](quality/temporal/rotor-band.md) | Log loss ↓ | Improved |

### Set models

| Task | Architecture question | Metric | Control result |
|---|---|---|---|
| `v4-sets-clearance` | [Can a neural model estimate collision risk for a cluster of vehicles?](quality/sets/clearance.md) | RMSE ↓ | Improved |
| `v4-sets-clearing-price` | [What price clears an unordered supply auction?](quality/sets/clearing-price.md) | RMSE ↓ | Improved |
| `v4-sets-digit-share` | [Can a bag-level regressor learn the fraction of high digits?](quality/sets/digit-share.md) | RMSE ↓ | Improved |

## Performance under a quality constraint (6)

### Small language models

| Task | Architecture question | Metric | Control result |
|---|---|---|---|
| `v4-slm-dialogue` | [How compact can a decoder for a shared conversation be?](perf/slm/dialogue.md) | Log loss ↓ | Improved |

### Generative retrieval

| Task | Architecture question | Metric | Control result |
|---|---|---|---|
| `v4-gr-household` | [How small can a shared television recommender be?](perf/gr/household.md) | NDCG@10 ↑ | Improved |

### Neural ranking and ads

| Task | Architecture question | Metric | Control result |
|---|---|---|---|
| `v4-dnn-lesson-fit` | [How small can an adaptive practice recommender be?](perf/dnn/lesson-fit.md) | NDCG@10 ↑ | Improved |

### Computer vision

| Task | Architecture question | Metric | Control result |
|---|---|---|---|
| `v4-vision-dye-unmixing` | [How compact can a two-dye microscopy decoder be?](perf/vision/dye-unmixing.md) | RMSE ↓ | Starter retained |

### Tabular models

| Task | Architecture question | Metric | Control result |
|---|---|---|---|
| `v4-tabular-dual-gauge` | [Which compact network can reconcile two disagreeing gauges?](perf/tabular/dual-gauge.md) | RMSE ↓ | Improved |

### Time series

| Task | Architecture question | Metric | Control result |
|---|---|---|---|
| `v4-temporal-motor-inertia` | [Can a compact controller predict motor speed after a control hold?](perf/temporal/motor-inertia.md) | RMSE ↓ | Improved |

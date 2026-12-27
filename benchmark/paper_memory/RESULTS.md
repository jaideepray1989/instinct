# Astra High with and without paper memory

[Design and interpretation](README.md) · [Paper index](PAPERS.md) · [Full statistics](results/summary.json) · [Lock receipts](results/receipts.json)

Each arm made 90 continuation decisions from 30 fixed plateaus and three independent researcher contexts. A break must pass the [practical gain and quality rules](../autoresearch/SCORING.md) on validation and the held-out pack. An interval-supported break meets a stricter seed criterion.

| Endpoint | Astra High | High + Reflect | Difference in percentage points |
|---|---:|---:|---:|
| Primary confirmed | 53/90 (58.9%) | 54/90 (60.0%) | +1.1 |
| Replication confirmed | 55/90 (61.1%) | 49/90 (54.4%) | -6.7 |
| Confirmed in both packs | 44/90 (48.9%) | 45/90 (50.0%) | +1.1 |
| Interval support in both packs | 5/90 (5.6%) | 9/90 (10.0%) | +4.4 |
| Validation threshold reached by trial 5 | 51/90 (56.7%) | 52/90 (57.8%) | +1.1 |
| Validation threshold reached by trial 7 | 67/90 (74.4%) | 67/90 (74.4%) | +0.0 |
| Validation threshold reached by trial 8 | 73/90 (81.1%) | 71/90 (78.9%) | -2.2 |

The opening batch differed in 72/90 pairs after ignoring proposal order. The final architecture differed in 38/90. Across all six contexts there were 68 distinct task and architecture combinations. On 11 tasks all six researchers chose the same architecture.

## Paired outcomes

For each interval, average the three paired break differences per task and resample the 30 tasks with replacement 20,000 times. Shared research contexts, underlying data sources and correlated tasks limit the interpretation of these descriptive 95% intervals. The replication changes evaluation examples and model initialization seeds while keeping the original decisions.

| Pack | Both broke | Plain only | Reflect only | Neither | 95% interval for Reflect minus plain, pp |
|---|---:|---:|---:|---:|---:|
| [pack1](results/pack1.jsonl) | 52 | 1 | 2 | 35 | [-2.2, +4.4] |
| [pack2](results/pack2.jsonl) | 49 | 6 | 0 | 35 | [-13.3, -1.1] |

The continuous comparison below counts any eligible test gain difference over 1e-9. A failed gate loses to an eligible model. Two failures tie. Small numerical wins can fall below the confirmation threshold.

| Pack | Higher objective for plain | Ties | Higher objective for Reflect |
|---|---:|---:|---:|
| pack1 | 16 | 54 | 20 |
| pack2 | 18 | 52 | 20 |

## Primary results by group

Counts in the last column refer to different locked architectures. Each section partitions the same pairs.

| Group | Pairs | Plain confirmed | Reflect confirmed | Difference, pp | Different choices |
|---|---:|---:|---:|---:|---:|
| All | 90 | 53 | 54 | +1.1 | 38 |
| order · 247 | 30 | 18 | 19 | +3.3 | 12 |
| order · 731 | 30 | 17 | 18 | +3.3 | 14 |
| order · 946 | 30 | 18 | 17 | -3.3 | 12 |
| track · perf | 18 | 12 | 12 | +0.0 | 5 |
| track · quality | 72 | 41 | 42 | +1.4 | 33 |
| family · dnn | 15 | 6 | 6 | +0.0 | 6 |
| family · gr | 15 | 12 | 11 | -6.7 | 4 |
| family · sets | 9 | 9 | 9 | +0.0 | 3 |
| family · slm | 15 | 11 | 12 | +6.7 | 11 |
| family · tabular | 9 | 3 | 4 | +11.1 | 5 |
| family · temporal | 12 | 6 | 6 | +0.0 | 4 |
| family · vision | 15 | 6 | 6 | +0.0 | 5 |

## What was retrieved

At least one card appeared on 29 of 30 tasks. Researchers attributed a batch or last edit to a paper in 32/90 continuations. The locked model came from an attributed submission in 18/90. The first submission covers three candidates. Attribution is self-reported and cannot establish that the paper caused a selection.

| Card | Tasks shown per repeat | Submissions citing it across repeats | Locked models from those submissions |
|---|---:|---:|---:|
| [dnn/1703.04247v1](https://arxiv.org/abs/1703.04247v1) | 5 | 18 | 9 |
| [dnn/1706.06978v4](https://arxiv.org/abs/1706.06978v4) | 5 | 0 | 0 |
| [gr/1511.06939v4](https://arxiv.org/abs/1511.06939v4) | 2 | 0 | 0 |
| [gr/1809.07426v1](https://arxiv.org/abs/1809.07426v1) | 2 | 0 | 0 |
| [gr/1904.06690v2](https://arxiv.org/abs/1904.06690v2) | 5 | 0 | 0 |
| [gr/2305.05065v3](https://arxiv.org/abs/2305.05065v3) | 1 | 1 | 1 |
| [sets/1612.00593v2](https://arxiv.org/abs/1612.00593v2) | 3 | 4 | 3 |
| [sets/1703.06114v3](https://arxiv.org/abs/1703.06114v3) | 3 | 4 | 1 |
| [slm/1705.03122v3](https://arxiv.org/abs/1705.03122v3) | 5 | 1 | 1 |
| [slm/1706.03762v7](https://arxiv.org/abs/1706.03762v7) | 1 | 0 | 0 |
| [slm/2104.09864v5](https://arxiv.org/abs/2104.09864v5) | 4 | 0 | 0 |
| [tabular/2004.13912v2](https://arxiv.org/abs/2004.13912v2) | 3 | 1 | 1 |
| [tabular/2203.05556v4](https://arxiv.org/abs/2203.05556v4) | 1 | 0 | 0 |
| [temporal/2201.12740v3](https://arxiv.org/abs/2201.12740v3) | 1 | 0 | 0 |
| [temporal/2210.02186v3](https://arxiv.org/abs/2210.02186v3) | 2 | 2 | 0 |
| [temporal/2211.14730v2](https://arxiv.org/abs/2211.14730v2) | 2 | 0 | 0 |
| [vision/1511.07122v3](https://arxiv.org/abs/1511.07122v3) | 5 | 4 | 1 |
| [vision/1602.07360v4](https://arxiv.org/abs/1602.07360v4) | 4 | 0 | 0 |
| [vision/1704.04861v1](https://arxiv.org/abs/1704.04861v1) | 1 | 4 | 1 |

## Per-task decisions

Each count is out of three orders. The final column gives the two local card IDs in order, if present. The [sessions](results/sessions.jsonl) preserve the proposals, validation fits, Reflect decisions and locks. Use the same line number in each pack file to find the refits.

| Task | Plain primary | Reflect primary | Plain replicated in both | Reflect replicated in both | Cards |
|---|---:|---:|---:|---:|---|
| [plateau.dnn.ad-wearout](../autoresearch/plateau/quality/dnn/ad-wearout.md) | 3 | 3 | 0 | 0 | dnn/1706.06978v4, dnn/1703.04247v1 |
| [plateau.dnn.appointments](../autoresearch/plateau/quality/dnn/appointments.md) | 0 | 0 | 0 | 0 | dnn/1703.04247v1, dnn/1706.06978v4 |
| [plateau.dnn.dispatch](../autoresearch/plateau/quality/dnn/dispatch.md) | 0 | 0 | 0 | 0 | dnn/1706.06978v4, dnn/1703.04247v1 |
| [plateau.dnn.lesson-fit](../autoresearch/plateau/perf/dnn/lesson-fit.md) | 3 | 3 | 3 | 3 | dnn/1703.04247v1, dnn/1706.06978v4 |
| [plateau.dnn.seller-trust](../autoresearch/plateau/quality/dnn/seller-trust.md) | 0 | 0 | 0 | 0 | dnn/1703.04247v1, dnn/1706.06978v4 |
| [plateau.gr.accessory](../autoresearch/plateau/quality/gr/accessory.md) | 0 | 0 | 0 | 0 | gr/1809.07426v1, gr/1904.06690v2 |
| [plateau.gr.alternation](../autoresearch/plateau/quality/gr/alternation.md) | 3 | 3 | 3 | 3 | gr/1904.06690v2, gr/1511.06939v4 |
| [plateau.gr.dislikes](../autoresearch/plateau/quality/gr/dislikes.md) | 3 | 2 | 3 | 2 | gr/1511.06939v4, gr/1904.06690v2 |
| [plateau.gr.household](../autoresearch/plateau/perf/gr/household.md) | 3 | 3 | 3 | 3 | gr/1904.06690v2, gr/2305.05065v3 |
| [plateau.gr.refill](../autoresearch/plateau/quality/gr/refill.md) | 3 | 3 | 3 | 3 | gr/1904.06690v2, gr/1809.07426v1 |
| [plateau.sets.clearance](../autoresearch/plateau/quality/sets/clearance.md) | 3 | 3 | 3 | 3 | sets/1703.06114v3, sets/1612.00593v2 |
| [plateau.sets.clearing-price](../autoresearch/plateau/quality/sets/clearing-price.md) | 3 | 3 | 3 | 3 | sets/1703.06114v3, sets/1612.00593v2 |
| [plateau.sets.digit-share](../autoresearch/plateau/quality/sets/digit-share.md) | 3 | 3 | 0 | 0 | sets/1703.06114v3, sets/1612.00593v2 |
| [plateau.slm.agreement](../autoresearch/plateau/quality/slm/agreement.md) | 0 | 0 | 0 | 0 | slm/1706.03762v7, slm/1705.03122v3 |
| [plateau.slm.dialect](../autoresearch/plateau/quality/slm/dialect.md) | 2 | 3 | 2 | 3 | slm/1705.03122v3, slm/2104.09864v5 |
| [plateau.slm.dialogue](../autoresearch/plateau/perf/slm/dialogue.md) | 3 | 3 | 3 | 3 | slm/1705.03122v3, slm/2104.09864v5 |
| [plateau.slm.operator](../autoresearch/plateau/quality/slm/operator.md) | 3 | 3 | 0 | 0 | slm/1705.03122v3, slm/2104.09864v5 |
| [plateau.slm.statement](../autoresearch/plateau/quality/slm/statement.md) | 3 | 3 | 3 | 3 | slm/1705.03122v3, slm/2104.09864v5 |
| [plateau.tabular.assay-alcohol](../autoresearch/plateau/quality/tabular/assay-alcohol.md) | 0 | 1 | 0 | 1 | tabular/2004.13912v2 |
| [plateau.tabular.clock-rate](../autoresearch/plateau/quality/tabular/clock-rate.md) | 0 | 0 | 0 | 0 | tabular/2004.13912v2 |
| [plateau.tabular.dual-gauge](../autoresearch/plateau/perf/tabular/dual-gauge.md) | 3 | 3 | 3 | 3 | tabular/2203.05556v4, tabular/2004.13912v2 |
| [plateau.temporal.coupling-switch](../autoresearch/plateau/quality/temporal/coupling-switch.md) | 0 | 0 | 0 | 0 | None |
| [plateau.temporal.motor-inertia](../autoresearch/plateau/perf/temporal/motor-inertia.md) | 0 | 0 | 0 | 0 | temporal/2201.12740v3, temporal/2210.02186v3 |
| [plateau.temporal.queue-depth](../autoresearch/plateau/quality/temporal/queue-depth.md) | 3 | 3 | 3 | 3 | temporal/2211.14730v2 |
| [plateau.temporal.rotor-band](../autoresearch/plateau/quality/temporal/rotor-band.md) | 3 | 3 | 3 | 3 | temporal/2210.02186v3, temporal/2211.14730v2 |
| [plateau.vision.dye-unmixing](../autoresearch/plateau/perf/vision/dye-unmixing.md) | 0 | 0 | 0 | 0 | vision/1704.04861v1, vision/1511.07122v3 |
| [plateau.vision.film-pits](../autoresearch/plateau/quality/vision/film-pits.md) | 3 | 3 | 3 | 3 | vision/1511.07122v3, vision/1602.07360v4 |
| [plateau.vision.optical-flow](../autoresearch/plateau/quality/vision/optical-flow.md) | 0 | 0 | 0 | 0 | vision/1511.07122v3, vision/1602.07360v4 |
| [plateau.vision.scanner-bands](../autoresearch/plateau/quality/vision/scanner-bands.md) | 0 | 0 | 0 | 0 | vision/1511.07122v3, vision/1602.07360v4 |
| [plateau.vision.slanted-writing](../autoresearch/plateau/quality/vision/slanted-writing.md) | 3 | 3 | 3 | 3 | vision/1511.07122v3, vision/1602.07360v4 |

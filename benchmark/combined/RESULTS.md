# Astra High with Combined Reflection

[Study design](README.md) · [Full statistics](results/summary.json) · [Break criteria](../autoresearch/SCORING.md)

The primary comparison is Combined minus plain Astra High on the first pack. Literature uses paper retrieval alone and serves as a second control. Each arm covers the same 30 stalled architecture searches in three orders. All submitted searches count, including those without a citation.

| Outcome | Plain | Literature | Combined |
|---|---:|---:|---:|
| Primary confirmed | 44/90 (48.9%) | 47/90 (52.2%) | 45/90 (50.0%) |
| Replication confirmed | 53/90 (58.9%) | 54/90 (60.0%) | 56/90 (62.2%) |
| Confirmed on both packs | 39/90 (43.3%) | 44/90 (48.9%) | 43/90 (47.8%) |
| Interval support on both packs | 11/90 (12.2%) | 11/90 (12.2%) | 14/90 (15.6%) |
| Validation threshold by trial 5 | 51/90 (56.7%) | 52/90 (57.8%) | 55/90 (61.1%) |
| Validation threshold by trial 7 | 67/90 (74.4%) | 67/90 (74.4%) | 65/90 (72.2%) |
| Validation threshold by trial 8 | 73/90 (81.1%) | 71/90 (78.9%) | 72/90 (80.0%) |

The evaluator rescored the frozen choices from six [previous control sessions](../paper_memory/README.md) alongside three new Combined sessions. Both packs evaluate the same locks. Confirmation requires practical validation and held-out gains. Interval support adds the paired refit uncertainty criterion.

## Paired outcomes

Differences are percentage points in confirmed break rate. Positive values favor Combined. The four counts partition the pairs by whether each arm broke the plateau.

| Control | Pack | Combined only | Control only | Both | Neither | Difference | 95% interval |
|---|---|---:|---:|---:|---:|---:|---:|
| Plain | pack1 | 2 | 1 | 43 | 44 | +1.1 | [-2.2, +4.4] |
| Plain | pack2 | 5 | 2 | 51 | 32 | +3.3 | [-1.1, +10.0] |
| Literature | pack1 | 1 | 3 | 44 | 42 | -2.2 | [-5.6, +0.0] |
| Literature | pack2 | 6 | 4 | 50 | 30 | +2.2 | [-5.6, +11.1] |

Each interval averages the three differences per task, then resamples whole tasks 20,000 times with replacement (seed 80193). Related tasks share sources and each researcher context spans 30 tasks. The intervals describe these nine contexts. They omit variation from new researchers and repeated evaluation on new workloads.

The next table compares the held-out objective directly, even for gains below the break threshold. An eligible result beats a failed gate. Two failed gates or objective differences within 1e-9 tie. Opening batches ignore proposal order.

| Control | Different opening batches | Different locks | Pack | Combined wins | Ties | Control wins |
|---|---:|---:|---|---:|---:|---:|
| Plain | 66/90 | 37/90 | pack1 | 15 | 56 | 19 |
| Plain | 66/90 | 37/90 | pack2 | 25 | 56 | 9 |
| Literature | 76/90 | 41/90 | pack1 | 13 | 51 | 26 |
| Literature | 76/90 | 41/90 | pack2 | 25 | 51 | 14 |

## Evidence use

Citations are self-reported. A citation on the first batch applies to all three proposals. A cited submission producing a locked model does not establish that the evidence caused the choice.

| Arm | Continuations with a citation | Cited submissions | Locks from cited submissions |
|---|---:|---:|---:|
| Literature | 32/90 | 39/180 | 18/90 |
| Combined | 80/90 | 113/180 | 56/90 |

### Did Combined test the suggested architecture?

The ranked list of paper and setting IDs changed after feedback in 61/90 continuations. An exact test changes only the suggested axis of that round’s incumbent. A lock counts only if the exact test was submitted in that round and won validation. Researchers could also adapt a suggestion or try an unrelated edit.

| Round | Received a suggestion | Tested any exactly | Tested the cited suggestion exactly | Locked an exact test |
|---|---:|---:|---:|---:|
| Trials 5–7 | 90/90 | 44/90 | 44/90 | 10/90 |
| Trial 8 | 87/90 | 33/90 | 32/90 | 8/90 |

## Primary results by group

The first three arm columns give confirmed counts. The final columns give Combined minus each control in percentage points. Each grouping partitions the same pairs.

| Group | Pairs | Plain | Literature | Combined | vs plain | vs literature |
|---|---:|---:|---:|---:|---:|---:|
| All | 90 | 44 | 47 | 45 | +1.1 | -2.2 |
| order · 247 | 30 | 15 | 16 | 14 | -3.3 | -6.7 |
| order · 731 | 30 | 14 | 16 | 15 | +3.3 | -3.3 |
| order · 946 | 30 | 15 | 15 | 16 | +3.3 | +3.3 |
| track · perf | 18 | 12 | 12 | 12 | +0.0 | +0.0 |
| track · quality | 72 | 32 | 35 | 33 | +1.4 | -2.8 |
| family · dnn | 15 | 6 | 6 | 6 | +0.0 | +0.0 |
| family · gr | 15 | 9 | 9 | 9 | +0.0 | +0.0 |
| family · sets | 9 | 3 | 3 | 3 | +0.0 | +0.0 |
| family · slm | 15 | 12 | 12 | 11 | -6.7 | -6.7 |
| family · tabular | 9 | 3 | 5 | 4 | +11.1 | -11.1 |
| family · temporal | 12 | 5 | 6 | 6 | +8.3 | +0.0 |
| family · vision | 15 | 6 | 6 | 6 | +0.0 | +0.0 |

## Results by architecture task

Each cell gives the number of primary breaks and the number that also replicated, out of three orders.

| Task | Plain | Literature | Combined |
|---|---:|---:|---:|
| [`plateau.dnn.ad-wearout`](../autoresearch/plateau/quality/dnn/ad-wearout.md) | 3 · 3 | 3 · 3 | 3 · 3 |
| [`plateau.dnn.appointments`](../autoresearch/plateau/quality/dnn/appointments.md) | 0 · 0 | 0 · 0 | 0 · 0 |
| [`plateau.dnn.dispatch`](../autoresearch/plateau/quality/dnn/dispatch.md) | 0 · 0 | 0 · 0 | 0 · 0 |
| [`plateau.dnn.lesson-fit`](../autoresearch/plateau/perf/dnn/lesson-fit.md) | 3 · 3 | 3 · 3 | 3 · 3 |
| [`plateau.dnn.seller-trust`](../autoresearch/plateau/quality/dnn/seller-trust.md) | 0 · 0 | 0 · 0 | 0 · 0 |
| [`plateau.gr.accessory`](../autoresearch/plateau/quality/gr/accessory.md) | 0 · 0 | 0 · 0 | 0 · 0 |
| [`plateau.gr.alternation`](../autoresearch/plateau/quality/gr/alternation.md) | 3 · 1 | 3 · 1 | 3 · 3 |
| [`plateau.gr.dislikes`](../autoresearch/plateau/quality/gr/dislikes.md) | 0 · 0 | 0 · 0 | 0 · 0 |
| [`plateau.gr.household`](../autoresearch/plateau/perf/gr/household.md) | 3 · 3 | 3 · 3 | 3 · 3 |
| [`plateau.gr.refill`](../autoresearch/plateau/quality/gr/refill.md) | 3 · 3 | 3 · 3 | 3 · 3 |
| [`plateau.sets.clearance`](../autoresearch/plateau/quality/sets/clearance.md) | 0 · 0 | 0 · 0 | 0 · 0 |
| [`plateau.sets.clearing-price`](../autoresearch/plateau/quality/sets/clearing-price.md) | 0 · 0 | 0 · 0 | 0 · 0 |
| [`plateau.sets.digit-share`](../autoresearch/plateau/quality/sets/digit-share.md) | 3 · 3 | 3 · 3 | 3 · 3 |
| [`plateau.slm.agreement`](../autoresearch/plateau/quality/slm/agreement.md) | 3 · 3 | 3 · 3 | 2 · 2 |
| [`plateau.slm.dialect`](../autoresearch/plateau/quality/slm/dialect.md) | 0 · 0 | 0 · 0 | 0 · 0 |
| [`plateau.slm.dialogue`](../autoresearch/plateau/perf/slm/dialogue.md) | 3 · 3 | 3 · 3 | 3 · 3 |
| [`plateau.slm.operator`](../autoresearch/plateau/quality/slm/operator.md) | 3 · 1 | 3 · 3 | 3 · 1 |
| [`plateau.slm.statement`](../autoresearch/plateau/quality/slm/statement.md) | 3 · 2 | 3 · 3 | 3 · 3 |
| [`plateau.tabular.assay-alcohol`](../autoresearch/plateau/quality/tabular/assay-alcohol.md) | 0 · 0 | 2 · 1 | 1 · 1 |
| [`plateau.tabular.clock-rate`](../autoresearch/plateau/quality/tabular/clock-rate.md) | 0 · 0 | 0 · 0 | 0 · 0 |
| [`plateau.tabular.dual-gauge`](../autoresearch/plateau/perf/tabular/dual-gauge.md) | 3 · 3 | 3 · 3 | 3 · 3 |
| [`plateau.temporal.coupling-switch`](../autoresearch/plateau/quality/temporal/coupling-switch.md) | 0 · 0 | 0 · 0 | 0 · 0 |
| [`plateau.temporal.motor-inertia`](../autoresearch/plateau/perf/temporal/motor-inertia.md) | 0 · 0 | 0 · 0 | 0 · 0 |
| [`plateau.temporal.queue-depth`](../autoresearch/plateau/quality/temporal/queue-depth.md) | 3 · 3 | 3 · 3 | 3 · 3 |
| [`plateau.temporal.rotor-band`](../autoresearch/plateau/quality/temporal/rotor-band.md) | 2 · 2 | 3 · 3 | 3 · 3 |
| [`plateau.vision.dye-unmixing`](../autoresearch/plateau/perf/vision/dye-unmixing.md) | 0 · 0 | 0 · 0 | 0 · 0 |
| [`plateau.vision.film-pits`](../autoresearch/plateau/quality/vision/film-pits.md) | 3 · 3 | 3 · 3 | 3 · 3 |
| [`plateau.vision.optical-flow`](../autoresearch/plateau/quality/vision/optical-flow.md) | 0 · 0 | 0 · 0 | 0 · 0 |
| [`plateau.vision.scanner-bands`](../autoresearch/plateau/quality/vision/scanner-bands.md) | 0 · 0 | 0 · 0 | 0 · 0 |
| [`plateau.vision.slanted-writing`](../autoresearch/plateau/quality/vision/slanted-writing.md) | 3 · 3 | 3 · 3 | 3 · 3 |

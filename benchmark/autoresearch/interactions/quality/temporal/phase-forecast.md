# Should a phase-averaged demand forecast be anchored to the last cycle?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Time series · `interactions.temporal.phase-forecast`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Forecast the next four demand readings from three consecutive eight-sample cycles. Future readings are unavailable. Replace the raw window with three copies of the phase-wise cycle mean. Separately add the corresponding four readings of the latest cycle to the output.

**Data** · Simulated cyclic demand with independent phases, random harmonics, a local slope and white noise. Input protocol shared with `search.temporal.demand-cycle`.

**Evaluation** · Public test windows drawn independently from the same process.

**Objective** · RMSE ↓. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Phase averaging smooths noise but erases differences between cycles. An explicit last-cycle baseline can reintroduce the recent level or carry forward noise the encoder removed.

Factor A switches on `phase_mean`. Factor B switches on `seasonal_skip`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **RMSE ↓**. Each of the 24 refits uses the same 512 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| **base** ✓ | 932 | 0.213077 · 0.212634 | 0.212855 | 0.202444 – 0.230223 | 0.214047 |
| B | 932 | 0.221331 · 0.21715 | 0.219241 | 0.218128 – 0.226848 | 0.22164 |
| A | 932 | 0.58442 · 0.581707 | 0.583064 | 0.578414 – 0.617065 | 0.594825 |
| AB | 932 | 0.343373 · 0.34685 | 0.345111 | 0.337605 – 0.36587 | 0.346113 |

**Starter retained** · The locked model's signed gain over the starter was -0 on validation and +0 on test. It won 0 of 24 pairs. The 95% paired interval is [+0, +0]. The required gains were 0.00212855 and 0.00214047, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.244337 | [+0.181267, +0.307408] | synergy | Yes | -0.125871 |
| First pack | +0.256304 | [+0.252607, +0.260002] | synergy | Yes | -0.124474 |
| Replication | +0.239064 | [+0.234556, +0.243573] | synergy | Yes | -0.118411 |

**Synergy** on both packs. The additive forecast missed.

The practical boundaries are ±0.00214047 on the first pack and ±0.00207597 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 512 examples. The starter averaged 0.207597 and the selection averaged 0.207597. Signed gain was +0 with a 95% paired interval of [+0, +0]. **Starter retained**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.temporal.phase-forecast .grove/phase-forecast-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L131) · [Held-out scores](../../../results/research-refits.jsonl#L131) · [Replication](../../../results/research-replication.jsonl#L131) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

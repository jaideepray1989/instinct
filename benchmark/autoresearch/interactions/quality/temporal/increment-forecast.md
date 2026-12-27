# Can a level shortcut recover the information discarded by differencing?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Time series · `interactions.temporal.increment-forecast`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Forecast four readings from sixteen observed values of a sensor with unknown gain, offset and weak oscillations. All transforms must use the observed window. Replace levels with successive differences preceded by zero. Separately add the last observed reading to every output horizon.

**Data** · Simulated affine drift with randomized sinusoidal perturbations and sensor gain. Input protocol shared with `transfer.temporal.trend`.

**Evaluation** · New sensors have larger offsets and different amplification.

**Objective** · RMSE ↓. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Increments isolate local changes and discard absolute level. A last-reading path restores that level but can also propagate the final observation's noise.

Factor A switches on `increments`. Factor B switches on `last_skip`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 512 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 676 | 0.223638 · 0.191315 | 0.207476 | 0.478687 · 0.580782 · 0.432656 | 0.497375 |
| B | 676 | 0.128316 · 0.139011 | 0.133663 | 0.269057 · 0.230526 · 0.305339 | 0.268307 |
| A | 676 | 0.999683 · 0.99782 | 0.998751 | 3.80434 · 3.80898 · 3.80877 | 3.80736 |
| **AB** ✓ | 676 | 0.125074 · 0.124757 | 0.124915 | 0.22468 · 0.212182 · 0.216453 | 0.217772 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.0825609 on validation and +0.279603 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.0824672, +0.47674]. The required gains were 0.00207476 and 0.00497375, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.800023 | [+0.536556, +1.06349] | synergy | Yes | +0.00874797 |
| Test | +3.36052 | [+3.08842, +3.63262] | synergy | Yes | +0.0505357 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 512 examples. The starter averaged 0.615028 and the selection averaged 0.220916. Signed gain was +0.394112 with a 95% paired interval of [+0.0661761, +0.722048]. **Confirmed with interval support**.

The replication contrast was +3.32098 (synergy). The interval supports this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.temporal.increment-forecast .grove/increment-forecast-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L129) · [Held-out scores](../../../results/research-refits.jsonl#L129) · [Replication](../../../results/research-replication.jsonl#L129) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

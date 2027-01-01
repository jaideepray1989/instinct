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

Scores use **RMSE ↓**. Each of the 24 refits uses the same 512 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 676 | 0.223638 · 0.191315 | 0.207476 | 0.381184 – 0.881728 | 0.545498 |
| B | 676 | 0.128316 · 0.139011 | 0.133663 | 0.221151 – 0.370241 | 0.271393 |
| A | 676 | 0.999683 · 0.99782 | 0.998751 | 4.26678 – 4.2872 | 4.27842 |
| **AB** ✓ | 676 | 0.125074 · 0.124757 | 0.124915 | 0.193683 – 0.207276 | 0.201175 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.0825609 on validation and +0.344322 on test. It won 24 of 24 pairs. The 95% paired interval is [+0.289584, +0.39906]. The required gains were 0.00207476 and 0.00545498, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.800023 | [+0.536556, +1.06349] | synergy | Yes | +0.00874797 |
| First pack | +3.80314 | [+3.7509, +3.85539] | synergy | Yes | +0.0702173 |
| Replication | +3.52594 | [+3.49007, +3.56181] | synergy | Yes | +0.0508371 |

**Synergy** on both packs. The additive forecast missed.

The practical boundaries are ±0.00545498 on the first pack and ±0.00486213 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 512 examples. The starter averaged 0.486213 and the selection averaged 0.223485. Signed gain was +0.262728 with a 95% paired interval of [+0.225453, +0.300003]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.temporal.increment-forecast .grove/increment-forecast-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L129) · [Held-out scores](../../../results/research-refits.jsonl#L129) · [Replication](../../../results/research-replication.jsonl#L129) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

# How does per-channel normalization affect lagged multiplicative features?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Time series · `interactions.temporal.lag-calibration`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

From 24 paired samples identify which of two noisy instruments leads the other. Neither the delay nor the clean signal is observed. Standardize each channel over time and add cross-channel product averages at delays of one to four samples in both directions.

**Data** · Simulated paired channels observing a common random process with one to three steps of delay. Input protocol shared with `transfer.temporal.lead-lag`.

**Evaluation** · Sensor gains and channel offsets vary more widely at deployment.

**Objective** · Log loss ↓. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Lag products can reveal direction but respond to sensor scale and offset. Channel normalization may improve comparisons across delays or discard useful amplitude information.

Factor A switches on `standardize`. Factor B switches on `lag_products`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 512 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 314 | 0.265672 · 0.343153 | 0.304413 | 0.636957 · 0.392719 · 0.413803 | 0.48116 |
| **B** ✓ | 530 | 0.0830402 · 0.082218 | 0.0826291 | 0.228233 · 0.204655 · 0.232035 | 0.221641 |
| A | 314 | 0.219388 · 0.289271 | 0.25433 | 0.319428 · 0.235967 · 0.253165 | 0.26952 |
| AB | 530 | 0.088654 · 0.0850465 | 0.0868503 | 0.108623 · 0.0963875 · 0.102845 | 0.102619 |

**Confirmed** · The locked model's signed gain over the starter was +0.221783 on validation and +0.259519 on test. It won 3 of 3 pairs. The 95% paired interval is [-0.0615651, +0.580603]. The required gains were 0.00304413 and 0.0048116, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.0543042 | [-0.0848789, -0.0237295] | antagonism | Yes | -0.00422118 |
| Test | -0.0926178 | [-0.320142, +0.134906] | antagonism | No | +0.119022 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 512 examples. The starter averaged 0.432893 and the selection averaged 0.169102. Signed gain was +0.263791 with a 95% paired interval of [+0.131967, +0.395614]. **Confirmed with interval support**.

The replication contrast was -0.129615 (antagonism). The interval supports this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.temporal.lag-calibration .grove/lag-calibration-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L130) · [Held-out scores](../../../results/research-refits.jsonl#L130) · [Replication](../../../results/research-replication.jsonl#L130) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

# Can signed logarithms stabilize quadratic assay features?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Tabular models · `interactions.tabular.assay-curvature`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Predict standardized alcohol content from the twelve remaining standardized wine measurements in their original order. Cultivar labels are unavailable to the network. Instruments may clip an unusually high or low reading. Compress each reading with a signed log(1 + magnitude) and test adding a projection of the resulting squared measurements to the hidden layer.

**Data** · UCI Wine via scikit-learn, 178 samples split 60/20/20 by stratified row. Alcohol is removed from inputs. All means and scales are fitted on training rows. Input protocol shared with `plateau.tabular.assay-alcohol`.

**Evaluation** · Independent held-out rows measured with tighter instrument saturation limits.

**Objective** · RMSE ↓. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Squaring emphasizes extreme readings that a clipped instrument may suppress. Compressing before squaring may reduce sensitivity to extremes but weaken useful curvature.

Factor A switches on `signed_log`. Factor B switches on `squares`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 36 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| **base** ✓ | 337 | 0.570966 · 0.647571 | 0.609268 | 0.680517 · 0.689343 · 0.689426 | 0.686429 |
| B | 625 | 0.685485 · 0.630917 | 0.658201 | 0.763696 · 0.764826 · 0.677571 | 0.735364 |
| A | 337 | 0.595231 · 0.643333 | 0.619282 | 0.673625 · 0.689895 · 0.714409 | 0.692643 |
| AB | 625 | 0.621567 · 0.615259 | 0.618413 | 0.711358 · 0.744523 · 0.697683 | 0.717854 |

**Starter retained** · The locked model's signed gain over the starter was -0 on validation and +0 on test. It won 0 of 3 pairs. The 95% paired interval is [+0, +0]. The required gains were 0.00609268 and 0.00686429, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.0498007 | [-0.437878, +0.53748] | synergy | No | +0.000868559 |
| Test | +0.0237242 | [-0.0270494, +0.0744978] | synergy | No | -0.0252115 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 36 examples. The starter averaged 0.704672 and the selection averaged 0.704672. Signed gain was +0 with a 95% paired interval of [+0, +0]. **Starter retained**.

The replication contrast was +0.0426215 (synergy). The interval does not resolve this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.tabular.assay-curvature .grove/assay-curvature-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L125) · [Held-out scores](../../../results/research-refits.jsonl#L125) · [Replication](../../../results/research-replication.jsonl#L125) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

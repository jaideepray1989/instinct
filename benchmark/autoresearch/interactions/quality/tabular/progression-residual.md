# Does a direct linear path complement a saturating progression model?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Tabular models · `interactions.tabular.progression-residual`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Predict standardized one-year progression from ten baseline measurements. No additional patient measurements are available. Replace ReLU with a hyperbolic tangent and add a linear predictor from the original measurements to the network output.

**Data** · scikit-learn Diabetes, 442 patients, random 60/20/20 split. Train-only target z scores. Input protocol shared with `search.tabular.progression`.

**Evaluation** · Public test partition from the same collection. Each pack samples 90% of these held-out rows, rounded down, without replacement. Packs can overlap.

**Objective** · RMSE ↓. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

A bounded hidden layer can learn corrections around ordinary measurements. A shortcut may restore linear extrapolation lost in saturated units or amplify outliers.

Factor A switches on `tanh`. Factor B switches on `linear_skip`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 80 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| **base** ✓ | 289 | 0.78057 · 0.776409 | 0.77849 | 0.705504 · 0.727398 · 0.712815 | 0.715239 |
| B | 300 | 0.791529 · 0.780201 | 0.785865 | 0.702916 · 0.696551 · 0.703915 | 0.701127 |
| A | 289 | 0.802615 · 0.807455 | 0.805035 | 0.694083 · 0.703974 · 0.681927 | 0.693328 |
| AB | 300 | 0.797315 · 0.802394 | 0.799854 | 0.713322 · 0.696055 · 0.670127 | 0.693168 |

**Starter retained** · The locked model's signed gain over the starter was -0 on validation and +0 on test. It won 0 of 3 pairs. The 95% paired interval is [+0, +0]. The required gains were 0.0077849 and 0.00715239, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.0125566 | [-0.0344975, +0.0596107] | synergy | No | -0.013989 |
| Test | -0.0139518 | [-0.0502286, +0.022325] | antagonism | No | +0.000160237 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 80 examples. The starter averaged 0.696872 and the selection averaged 0.696872. Signed gain was +0 with a 95% paired interval of [+0, +0]. **Starter retained**.

The replication contrast was -0.00478752 (additive). The interval does not resolve this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.tabular.progression-residual .grove/progression-residual-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L128) · [Held-out scores](../../../results/research-refits.jsonl#L128) · [Replication](../../../results/research-replication.jsonl#L128) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

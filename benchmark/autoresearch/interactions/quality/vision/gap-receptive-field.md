# Does explicit mask encoding help a dilated inpainting network?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Computer vision · `interactions.vision.gap-receptive-field`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Restore a missing strip of an 8×8 digit from zero-filled pixels and a validity mask. Copy observed pixels exactly. Score all 64 intensities. Add features from a convolution over the validity mask. Test dilation two in place of dilation one on the first image convolution.

**Data** · UCI optical digits via scikit-learn load_digits, fixed stratified scan partitions. Randomly remove a horizontal or vertical strip inside the scan. Input protocol shared with `transfer.vision.sensor-gap`.

**Evaluation** · The missing strip widens at test time. Its location and orientation remain unknown in advance.

**Objective** · RMSE ↓. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Dilation sees beyond a missing strip but skips adjacent observations. Mask features may help distinguish unavailable neighbors from valid background in a larger receptive field.

Factor A switches on `mask_branch`. Factor B switches on `dilated`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 399 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 229 | 0.0925425 · 0.0966195 | 0.094581 | 0.207572 · 0.190985 · 0.188472 | 0.195676 |
| B | 229 | 0.0953535 · 0.104296 | 0.099825 | 0.191173 · 0.187896 · 0.182269 | 0.187113 |
| **A** ✓ | 337 | 0.0913206 · 0.0968248 | 0.0940727 | 0.18895 · 0.21987 · 0.157464 | 0.188761 |
| AB | 337 | 0.0937249 · 0.0982263 | 0.0959756 | 0.176731 · 0.21282 · 0.178756 | 0.189436 |

**Below confirmation criteria** · The locked model's signed gain over the starter was +0.000508275 on validation and +0.00691512 on test. It won 2 of 3 pairs. The 95% paired interval is [-0.0716254, +0.0854556]. The required gains were 0.00094581 and 0.00195676, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.00334111 | [-0.0339439, +0.0406261] | synergy | No | -0.00190289 |
| Test | -0.00923793 | [-0.0497957, +0.0313199] | antagonism | No | -0.00232281 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 399 examples. The starter averaged 0.181929 and the selection averaged 0.185824. Signed gain was -0.00389442 with a 95% paired interval of [-0.0865125, +0.0787236]. **Regressed**.

The replication contrast was +0.00208959 (synergy). The interval does not resolve this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.vision.gap-receptive-field .grove/gap-receptive-field-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L136) · [Held-out scores](../../../results/research-refits.jsonl#L136) · [Replication](../../../results/research-replication.jsonl#L136) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

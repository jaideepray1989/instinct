# Is soft thresholding more useful when predicting an image correction?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Computer vision · `interactions.vision.noise-threshold`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Denoise a grayscale digit scan and predict all 64 clean intensities. Evaluate the unbounded predictions without output clipping. Replace the hidden ReLU with signed soft shrinkage at threshold 0.15. Test adding the observed image directly to the predicted output.

**Data** · UCI optical digits via scikit-learn load_digits, fixed stratified scan partitions. Independent Gaussian sensor noise followed by saturation to the unit interval. Input protocol shared with `transfer.vision.grain`.

**Evaluation** · Held-out scans have higher noise variance than any development scan.

**Objective** · RMSE ↓. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Soft shrinkage suppresses weak signed features. The residual path can preserve faint strokes that shrinkage might remove when reconstructing every intensity directly.

Factor A switches on `soft_threshold`. Factor B switches on `residual`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 399 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 229 | 0.097397 · 0.111794 | 0.104596 | 0.179973 · 0.188604 · 0.19063 | 0.186403 |
| **B** ✓ | 229 | 0.0894967 · 0.0874091 | 0.0884529 | 0.178975 · 0.182693 · 0.182845 | 0.181504 |
| A | 229 | 0.094476 · 0.108129 | 0.101302 | 0.18611 · 0.180009 · 0.179589 | 0.181903 |
| AB | 229 | 0.0879397 · 0.0890859 | 0.0885128 | 0.18316 · 0.186688 · 0.183323 | 0.184391 |

**Confirmed** · The locked model's signed gain over the starter was +0.0161426 on validation and +0.0048985 on test. It won 3 of 3 pairs. The 95% paired interval is [-0.0038089, +0.0136059]. The required gains were 0.00104596 and 0.00186403, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.00335315 | [-0.0286279, +0.0219216] | antagonism | No | -5.98989e-05 |
| Test | -0.00738618 | [-0.027519, +0.0127466] | antagonism | No | -0.00288638 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 399 examples. The starter averaged 0.185863 and the selection averaged 0.189177. Signed gain was -0.00331388 with a 95% paired interval of [-0.0230672, +0.0164394]. **Regressed**.

The replication contrast was -0.00268498 (antagonism). The interval does not resolve this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.vision.noise-threshold .grove/noise-threshold-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L138) · [Held-out scores](../../../results/research-refits.jsonl#L138) · [Replication](../../../results/research-replication.jsonl#L138) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

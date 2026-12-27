# Should a digit CNN normalize both the scan and its first feature maps?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Computer vision · `interactions.vision.exposure-norms`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Classify 8×8 grayscale digit scans under unknown gain, brightness offset and read noise. Each prediction must use only the supplied scan. Standardize intensities within each scan and test three-group normalization of first-layer feature maps before rectification.

**Data** · UCI optical digits via scikit-learn load_digits, fixed stratified scan partitions. Simulated affine intensity response and Gaussian read noise. Input protocol shared with `transfer.vision.exposure`.

**Evaluation** · Test scans have lower gain and a brighter background than development scans.

**Objective** · Log loss ↓. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Input standardization removes global brightness shifts before filtering. Group normalization may recover similar invariance after filtering or stabilize a different source of activation variation.

Factor A switches on `standardize`. Factor B switches on `group_norm`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 399 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 3,358 | 0.283392 · 0.334843 | 0.309117 | 0.975087 · 1.07997 · 1.29725 | 1.11744 |
| B | 3,358 | 0.189995 · 0.220787 | 0.205391 | 0.410893 · 0.428126 · 0.704511 | 0.51451 |
| A | 3,358 | 0.164174 · 0.218296 | 0.191235 | 0.202048 · 0.169295 · 0.241514 | 0.204286 |
| **AB** ✓ | 3,358 | 0.17029 · 0.179356 | 0.174823 | 0.201386 · 0.157189 · 0.188917 | 0.182497 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.134294 on validation and +0.934939 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.518474, +1.3514]. The required gains were 0.00309117 and 0.0111744, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.087314 | [-0.242313, +0.0676849] | antagonism | No | +0.0164121 |
| Test | -0.581138 | [-0.710505, -0.451771] | antagonism | Yes | +0.0217885 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 399 examples. The starter averaged 1.56415 and the selection averaged 0.211793. Signed gain was +1.35235 with a 95% paired interval of [+0.0595985, +2.64511]. **Confirmed with interval support**.

The replication contrast was -0.943866 (antagonism). The interval does not resolve this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.vision.exposure-norms .grove/exposure-norms-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L135) · [Held-out scores](../../../results/research-refits.jsonl#L135) · [Replication](../../../results/research-replication.jsonl#L135) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

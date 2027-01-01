# Does explicit mask encoding help a dilated inpainting network?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Computer vision · `interactions.vision.gap-receptive-field`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Restore a missing strip of an 8×8 digit from zero-filled pixels and a validity mask. Copy observed pixels exactly. Score all 64 intensities. Fill gaps with observed 3×3 neighborhood means and add a convolution over the missingness mask. Test dilation two on both image convolutions.

**Data** · UCI optical digits via scikit-learn load_digits, fixed stratified scan partitions. Randomly remove a horizontal or vertical strip inside the scan. Input protocol shared with `transfer.vision.sensor-gap`.

**Evaluation** · The missing strip widens at test time. Its location and orientation remain unknown in advance.

**Objective** · RMSE ↓. Each architecture trains for 56 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Dilation sees beyond a missing strip but skips adjacent observations. Mask features may help distinguish unavailable neighbors from valid background in a larger receptive field.

Factor A switches on `mask_branch`. Factor B switches on `dilated`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **RMSE ↓**. Each of the 24 refits uses the same 399 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| **base** ✓ | 229 | 0.0948258 · 0.0993644 | 0.0970951 | 0.174405 – 0.192645 | 0.182793 |
| B | 229 | 0.114232 · 0.116454 | 0.115343 | 0.157135 – 0.166567 | 0.160919 |
| A | 337 | 0.09509 · 0.0998606 | 0.0974753 | 0.159137 – 0.185068 | 0.172233 |
| AB | 337 | 0.0995166 · 0.105858 | 0.102687 | 0.155184 – 0.220859 | 0.173615 |

**Starter retained** · The locked model's signed gain over the starter was -0 on validation and +0 on test. It won 0 of 24 pairs. The 95% paired interval is [+0, +0]. The required gains were 0.000970951 and 0.00182793, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.0130356 | [-0.0116612, +0.0377323] | synergy | No | -0.00521195 |
| First pack | -0.0232567 | [-0.0306105, -0.0159028] | antagonism | Yes | -0.0126966 |
| Replication | -0.0247288 | [-0.0326384, -0.0168193] | antagonism | Yes | -0.0116141 |

**Antagonism** on both packs. The additive forecast missed.

The practical boundaries are ±0.00182793 on the first pack and ±0.00194099 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 399 examples. The starter averaged 0.194099 and the selection averaged 0.194099. Signed gain was +0 with a 95% paired interval of [+0, +0]. **Starter retained**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.vision.gap-receptive-field .grove/gap-receptive-field-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L136) · [Held-out scores](../../../results/research-refits.jsonl#L136) · [Replication](../../../results/research-replication.jsonl#L136) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

# Is soft thresholding more useful when predicting an image correction?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Computer vision · `interactions.vision.noise-threshold`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Denoise a grayscale digit scan and predict all 64 clean intensities. Evaluate the unbounded predictions without output clipping. Replace the hidden ReLU with signed soft shrinkage at threshold 0.42. Test adding the observed image directly to the predicted output.

**Data** · UCI optical digits via scikit-learn load_digits, fixed stratified scan partitions. Independent Gaussian sensor noise followed by saturation to the unit interval. Input protocol shared with `transfer.vision.grain`.

**Evaluation** · Held-out scans have higher noise variance than any development scan.

**Objective** · RMSE ↓. Each architecture trains for 32 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Soft shrinkage suppresses weak signed features. The residual path can preserve faint strokes that shrinkage might remove when reconstructing every intensity directly.

Factor A switches on `soft_threshold`. Factor B switches on `residual`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **RMSE ↓**. Each of the 24 refits uses the same 399 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 229 | 0.118135 · 0.167083 | 0.142609 | 0.179823 – 0.206737 | 0.192599 |
| **B** ✓ | 229 | 0.0919607 · 0.0938598 | 0.0929102 | 0.182339 – 0.204464 | 0.1916 |
| A | 229 | 0.157026 · 0.188704 | 0.172865 | 0.188372 – 0.22293 | 0.202233 |
| AB | 229 | 0.0931549 · 0.0936328 | 0.0933938 | 0.18941 – 0.20118 | 0.193806 |

**Below confirmation criteria** · The locked model's signed gain over the starter was +0.0496992 on validation and +0.000999114 on test. It won 14 of 24 pairs. The 95% paired interval is [-0.00224476, +0.00424299]. The required gains were 0.00142609 and 0.00192599, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.0297723 | [-0.070917, +0.130462] | synergy | No | -0.000483621 |
| First pack | +0.00742838 | [+0.00298738, +0.0118694] | synergy | Yes | -0.00220591 |
| Replication | +0.00726216 | [+0.00292154, +0.0116028] | synergy | Yes | -0.00272953 |

**Synergy** on both packs. The additive forecast missed.

The practical boundaries are ±0.00192599 on the first pack and ±0.00186857 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 399 examples. The starter averaged 0.186857 and the selection averaged 0.187926. Signed gain was -0.001069 with a 95% paired interval of [-0.00352625, +0.00138824]. **Regressed**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.vision.noise-threshold .grove/noise-threshold-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L138) · [Held-out scores](../../../results/research-refits.jsonl#L138) · [Replication](../../../results/research-replication.jsonl#L138) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

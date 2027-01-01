# Should scan contrast and intensity norm both be standardized?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Set models · `interactions.sets.bag-proportions`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Eight unordered 8 by 8 scans form one document. Predict the fraction showing a digit from five through nine. Each row contains one flattened scan. Only the bag fraction is supervised. Keep the prediction invariant to scan order. Standardize each flattened scan to zero mean and unit variance. Independently scale each resulting vector to unit Euclidean norm. All arms average learned scan features before the linear readout.

**Data** · UCI Optical Recognition of Handwritten Digits via scikit-learn. Scans split 999/399/399 by stratified row before constructing bags. Contrast and read noise are simulated. Input protocol shared with `plateau.sets.digit-share`.

**Evaluation** · Held-out scans have lower contrast and uneven background illumination.

**Objective** · RMSE ↓. Each architecture trains for 48 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Contrast normalization removes background offsets. Unit norm alone preserves these offsets and changes the scale reaching the encoder. The combination may suppress useful variation for estimating a proportion.

Factor A switches on `contrast`. Factor B switches on `unit_scan`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **RMSE ↓**. Each of the 24 refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 2,113 | 0.169574 · 0.183998 | 0.176786 | 0.170579 – 0.195689 | 0.179432 |
| B | 2,113 | 0.1844 · 0.185113 | 0.184757 | 0.177371 – 0.191699 | 0.181896 |
| **A** ✓ | 2,113 | 0.118873 · 0.156154 | 0.137514 | 0.104747 – 0.146032 | 0.125908 |
| AB | 2,113 | 0.17496 · 0.180877 | 0.177918 | 0.166526 – 0.17682 | 0.17252 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.0392727 on validation and +0.0535239 on test. It won 24 of 24 pairs. The 95% paired interval is [+0.0486839, +0.0583638]. The required gains were 0.00176786 and 0.00179432, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.0324346 | [-0.144591, +0.0797217] | antagonism | No | -0.0404047 |
| First pack | -0.0441478 | [-0.0493571, -0.0389385] | antagonism | Yes | -0.0466113 |
| Replication | -0.0428743 | [-0.0481547, -0.0375939] | antagonism | Yes | -0.0464138 |

**Antagonism** on both packs. The additive forecast missed.

The practical boundaries are ±0.00179432 on the first pack and ±0.00176794 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.176794 and the selection averaged 0.124829. Signed gain was +0.0519647 with a 95% paired interval of [+0.0478368, +0.0560927]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.sets.bag-proportions .grove/bag-proportions-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L113) · [Held-out scores](../../../results/research-refits.jsonl#L113) · [Replication](../../../results/research-replication.jsonl#L113) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

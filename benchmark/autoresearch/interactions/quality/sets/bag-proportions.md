# Does normalizing each scan help a bounded instance-level readout?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Set models · `interactions.sets.bag-proportions`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Eight unordered 8 by 8 scans form one document. Predict the fraction showing a digit from five through nine. Each row contains one flattened scan. Only the bag fraction is supervised. Keep the prediction invariant to scan order. Standardize each flattened scan. Independently replace a linear readout of the bag mean with an average of per-scan sigmoid predictions.

**Data** · UCI Optical Recognition of Handwritten Digits via scikit-learn. Scans split 999/399/399 by stratified row before constructing bags. Contrast and read noise are simulated. Input protocol shared with `plateau.sets.digit-share`.

**Evaluation** · Held-out scans have lower contrast and uneven background illumination.

**Objective** · RMSE ↓. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Averaging instance probabilities encodes a proportion but can saturate under changing contrast. Scan normalization may reduce this effect without individual digit labels.

Factor A switches on `contrast`. Factor B switches on `instance_sigmoid`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 2,113 | 0.157642 · 0.180582 | 0.169112 | 0.173746 · 0.172919 · 0.166085 | 0.170917 |
| B | 2,113 | 0.148029 · 0.148316 | 0.148172 | 0.141464 · 0.138412 · 0.163015 | 0.14763 |
| A | 2,113 | 0.101561 · 0.137379 | 0.11947 | 0.102805 · 0.0999731 · 0.100208 | 0.100995 |
| **AB** ✓ | 2,113 | 0.0973846 · 0.0855937 | 0.0914892 | 0.0950607 · 0.082614 · 0.0857305 | 0.0878017 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.0776227 on validation and +0.0831151 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.0675079, +0.0987224]. The required gains were 0.00169112 and 0.00170917, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.00704172 | [-0.151504, +0.165588] | synergy | No | +0.0279811 |
| Test | -0.0100926 | [-0.057248, +0.0370627] | antagonism | No | +0.0131938 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 0.173825 and the selection averaged 0.092183. Signed gain was +0.0816424 with a 95% paired interval of [+0.0732172, +0.0900676]. **Confirmed with interval support**.

The replication contrast was -0.00561309 (antagonism). The interval does not resolve this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.sets.bag-proportions .grove/bag-proportions-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L113) · [Held-out scores](../../../results/research-refits.jsonl#L113) · [Replication](../../../results/research-replication.jsonl#L113) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

# Do peak stroke features benefit from a shortcut around the second convolution?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Computer vision · `interactions.vision.stroke-pooling`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Classify a centered 8×8 grayscale scan as one of ten digits using both convolutional stages. Compare 2×2 average and maximum pooling after the first layer. Independently add the three-group normalized pooled maps to the second layer's output.

**Data** · UCI optical digits via scikit-learn load_digits, fixed stratified scan partitions. Input protocol shared with `search.vision.digit-pooling`.

**Evaluation** · Public held-out scans from the same population.

**Objective** · Log loss ↓. Each architecture trains for 24 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Max pooling keeps narrow stroke responses. Their direct contribution at the classifier could recover fine details or duplicate high responses already retained by the second layer.

Factor A switches on `max_pool`. Factor B switches on `residual`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the 24 refits uses the same 399 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 3,358 | 0.9314 · 0.928477 | 0.929939 | 0.753921 – 1.30302 | 1.02192 |
| B | 3,358 | 0.282096 · 0.38193 | 0.332013 | 0.232142 – 0.540683 | 0.352125 |
| A | 3,358 | 0.900354 · 0.896881 | 0.898617 | 0.603658 – 1.22196 | 0.866898 |
| **AB** ✓ | 3,358 | 0.27686 · 0.357517 | 0.317188 | 0.201116 – 0.460255 | 0.31081 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.61275 on validation and +0.71111 on test. It won 24 of 24 pairs. The 95% paired interval is [+0.654349, +0.767871]. The required gains were 0.00929939 and 0.0102192, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.0164963 | [-0.134845, +0.101852] | antagonism | No | +0.0148248 |
| First pack | -0.113707 | [-0.153414, -0.0739993] | antagonism | Yes | +0.0413151 |
| Replication | -0.111611 | [-0.145555, -0.077667] | antagonism | Yes | +0.0264362 |

**Antagonism** on both packs. The additive forecast missed.

The practical boundaries are ±0.0102192 on the first pack and ±0.0105102 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 399 examples. The starter averaged 1.05102 and the selection averaged 0.308065. Signed gain was +0.742953 with a 95% paired interval of [+0.681981, +0.803926]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.vision.stroke-pooling .grove/stroke-pooling-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L139) · [Held-out scores](../../../results/research-refits.jsonl#L139) · [Replication](../../../results/research-replication.jsonl#L139) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

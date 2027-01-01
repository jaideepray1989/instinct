# Can global pooling mitigate the effect of reflected canvas borders?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Computer vision · `interactions.vision.canvas-borders`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Predict one of ten digits placed at a variable offset on a 12×12 canvas. Use the entire canvas without test-time alignment or cropping. Use reflection instead of zero padding at the first convolution. Separately reduce the final feature maps to global channel means before the fixed-size readout.

**Data** · UCI optical digits via scikit-learn load_digits, fixed stratified scan partitions. Place each intact scan on a blank canvas at a random offset. Input protocol shared with `transfer.vision.canvas`.

**Evaluation** · Test images reach the canvas boundary. Training and validation leave a margin.

**Objective** · Log loss ↓. Each architecture trains for 16 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Reflection changes edge responses while global pooling removes precise location. A smaller border effect after pooling would suggest boundary details matter chiefly to location-specific weights.

Factor A switches on `reflect`. Factor B switches on `global_pool`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the 24 refits uses the same 399 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 3,358 | 2.21078 · 2.28326 | 2.24702 | 2.27914 – 2.30689 | 2.2919 |
| B | 3,358 | 2.3029 · 2.30289 | 2.30289 | 2.29599 – 2.30379 | 2.30197 |
| **A** ✓ | 3,358 | 2.20598 · 2.27759 | 2.24179 | 2.27338 – 2.30811 | 2.28994 |
| AB | 3,358 | 2.3025 · 2.30169 | 2.30209 | 2.29549 – 2.30429 | 2.302 |

**Below confirmation criteria** · The locked model's signed gain over the starter was +0.0052321 on validation and +0.00195242 on test. It won 20 of 24 pairs. The 95% paired interval is [+0.00050441, +0.00340043]. The required gains were 0.0224702 and 0.022919, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.00443161 | [-0.00478756, -0.00407565] | additive | Yes | -0.060308 |
| First pack | -0.00197711 | [-0.00338294, -0.000571272] | additive | Yes | -0.0120517 |
| Replication | -0.000974546 | [-0.00222798, +0.000278891] | additive | Yes | -0.0188863 |

**Additive** on both packs. The additive forecast matched.

The practical boundaries are ±0.022919 on the first pack and ±0.0228437 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 399 examples. The starter averaged 2.28437 and the selection averaged 2.28355. Signed gain was +0.000823259 with a 95% paired interval of [-0.000581775, +0.00222829]. **Below confirmation criteria**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.vision.canvas-borders .grove/canvas-borders-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L133) · [Held-out scores](../../../results/research-refits.jsonl#L133) · [Replication](../../../results/research-replication.jsonl#L133) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

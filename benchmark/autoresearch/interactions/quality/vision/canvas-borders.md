# Can coarse spatial pooling mitigate the effect of reflected canvas borders?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Computer vision · `interactions.vision.canvas-borders`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Predict one of ten digits placed at a variable offset on a 12×12 canvas. Use the entire canvas without test-time alignment or cropping. Use reflection instead of zero padding at the first convolution. Separately reduce the final feature maps to quadrant means before the fixed-size readout.

**Data** · UCI optical digits via scikit-learn load_digits, fixed stratified scan partitions. Place each intact scan on a blank canvas at a random offset. Input protocol shared with `transfer.vision.canvas`.

**Evaluation** · Test images reach the canvas boundary. Training and validation leave a margin.

**Objective** · Log loss ↓. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Reflection changes edge responses while coarse pooling removes precise location. A smaller border effect after pooling would suggest boundary details matter chiefly to location-specific weights.

Factor A switches on `reflect`. Factor B switches on `quadrants`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 399 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 3,358 | 1.30011 · 1.72793 | 1.51402 | 2.75658 · 2.75792 · 2.6008 | 2.7051 |
| B | 3,358 | 1.63375 · 2.0886 | 1.86117 | 2.4789 · 2.48703 · 2.4716 | 2.47918 |
| **A** ✓ | 3,358 | 1.24966 · 1.48909 | 1.36937 | 2.71911 · 2.67836 · 2.66942 | 2.68896 |
| AB | 3,358 | 1.62052 · 2.02072 | 1.82062 | 2.40193 · 2.44624 · 2.37241 | 2.40686 |

**Below confirmation criteria** · The locked model's signed gain over the starter was +0.144645 on validation and +0.0161382 on test. It won 2 of 3 pairs. The 95% paired interval is [-0.173546, +0.205822]. The required gains were 0.0151402 and 0.027051, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.104094 | [-0.953731, +0.745543] | antagonism | No | -0.451248 |
| Test | +0.0561767 | [-0.202897, +0.315251] | synergy | No | +0.0723149 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 399 examples. The starter averaged 2.66423 and the selection averaged 2.67114. Signed gain was -0.00690556 with a 95% paired interval of [-0.0793258, +0.0655147]. **Regressed**.

The replication contrast was +0.00219798 (additive). The interval does not resolve this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.vision.canvas-borders .grove/canvas-borders-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L133) · [Held-out scores](../../../results/research-refits.jsonl#L133) · [Replication](../../../results/research-replication.jsonl#L133) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

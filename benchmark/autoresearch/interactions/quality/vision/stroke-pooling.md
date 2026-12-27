# Do peak stroke features benefit from a shortcut around the second convolution?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Computer vision · `interactions.vision.stroke-pooling`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Classify a centered 8×8 grayscale scan as one of ten digits using both convolutional stages. Compare 2×2 average and maximum pooling after the first layer. Independently add the pooled maps to the second layer's output.

**Data** · UCI optical digits via scikit-learn load_digits, fixed stratified scan partitions. Input protocol shared with `search.vision.digit-pooling`.

**Evaluation** · Public held-out scans from the same population.

**Objective** · Log loss ↓. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Max pooling keeps narrow stroke responses. Their direct contribution at the classifier could recover fine details or duplicate high responses already retained by the second layer.

Factor A switches on `max_pool`. Factor B switches on `residual`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 399 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 3,358 | 0.250197 · 0.318494 | 0.284346 | 0.325861 · 0.262391 · 0.289949 | 0.292734 |
| B | 3,358 | 0.247379 · 0.315194 | 0.281286 | 0.307942 · 0.274954 · 0.267209 | 0.283368 |
| A | 3,358 | 0.218529 · 0.289353 | 0.253941 | 0.239032 · 0.195202 · 0.235916 | 0.223383 |
| **AB** ✓ | 3,358 | 0.199609 · 0.276309 | 0.237959 | 0.242679 · 0.209407 · 0.254173 | 0.23542 |

**Confirmed** · The locked model's signed gain over the starter was +0.0463873 on validation and +0.0573139 on test. It won 3 of 3 pairs. The 95% paired interval is [-0.00229877, +0.116927]. The required gains were 0.00284346 and 0.00292734, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.012923 | [-0.0274715, +0.0533175] | synergy | No | +0.0159827 |
| Test | -0.0214017 | [-0.0702849, +0.0274815] | antagonism | No | -0.0120365 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 399 examples. The starter averaged 0.253694 and the selection averaged 0.200475. Signed gain was +0.0532197 with a 95% paired interval of [-0.0184354, +0.124875]. **Confirmed**.

The replication contrast was -0.00296233 (antagonism). The interval does not resolve this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.vision.stroke-pooling .grove/stroke-pooling-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L139) · [Held-out scores](../../../results/research-refits.jsonl#L139) · [Replication](../../../results/research-replication.jsonl#L139) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

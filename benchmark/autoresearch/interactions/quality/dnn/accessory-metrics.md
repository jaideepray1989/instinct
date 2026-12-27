# Do coordinate products complement absolute compatibility gaps?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Neural ranking and ads · `interactions.dnn.accessory-metrics`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

A shopper has selected a device. Both devices and accessories have six compatibility coordinates. Choose how to represent the relationship between each pair. Score the same sixteen candidates with a shared neural network. Add learned projections of pairwise coordinate products and absolute coordinate differences to the same hidden layer of a shared scorer.

**Data** · Simulated choice data. Device and accessory features with choice probabilities driven by compatibility. Input protocol shared with `search.dnn.bundle`.

**Evaluation** · New device and accessory combinations.

**Objective** · NDCG@10 ↑. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Products reward agreement in direction and scale. Absolute gaps can distinguish close matches from large but misaligned coordinates. A negative interaction would suggest overlapping signals.

Factor A switches on `products`. Factor B switches on `distance`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **NDCG@10 ↑**. Each of the three refits uses the same 512 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 337 | 0.648752 · 0.602542 | 0.625647 | 0.689706 · 0.713807 · 0.669601 | 0.691038 |
| B | 505 | 0.71475 · 0.715871 | 0.715311 | 0.746542 · 0.754404 · 0.745173 | 0.748706 |
| A | 505 | 0.623793 · 0.638459 | 0.631126 | 0.65912 · 0.672107 · 0.667387 | 0.666205 |
| **AB** ✓ | 673 | 0.717733 · 0.717834 | 0.717784 | 0.743177 · 0.751628 · 0.744209 | 0.746338 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.0921364 on validation and +0.0552999 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.009439, +0.101161]. The required gains were 0.002 and 0.002, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.00300619 | [-0.396238, +0.390226] | antagonism | No | +0.00247283 |
| Test | +0.022465 | [-0.0254339, +0.070364] | synergy | No | -0.00236821 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 512 examples. The starter averaged 0.702674 and the selection averaged 0.733334. Signed gain was +0.03066 with a 95% paired interval of [+0.0100242, +0.0512959]. **Confirmed with interval support**.

The replication contrast was +0.0399599 (synergy). The interval does not resolve this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.dnn.accessory-metrics .grove/accessory-metrics-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L101) · [Held-out scores](../../../results/research-refits.jsonl#L101) · [Replication](../../../results/research-replication.jsonl#L101) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

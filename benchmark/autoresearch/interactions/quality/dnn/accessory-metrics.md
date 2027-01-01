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

Scores use **NDCG@10 ↑**. Each of the 24 refits uses the same 512 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 337 | 0.648752 · 0.602542 | 0.625647 | 0.61147 – 0.720377 | 0.673615 |
| B | 505 | 0.71475 · 0.715871 | 0.715311 | 0.720824 – 0.736272 | 0.727937 |
| A | 505 | 0.623793 · 0.638459 | 0.631126 | 0.630221 – 0.673377 | 0.649721 |
| **AB** ✓ | 673 | 0.717733 · 0.717834 | 0.717784 | 0.715229 – 0.732412 | 0.724155 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.0921364 on validation and +0.0505395 on test. It won 24 of 24 pairs. The 95% paired interval is [+0.03988, +0.061199]. The required gains were 0.002 and 0.002, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.00300619 | [-0.396238, +0.390226] | antagonism | No | +0.00247283 |
| First pack | +0.0201116 | [+0.0102697, +0.0299536] | synergy | Yes | -0.00378288 |
| Replication | +0.0245782 | [+0.0164961, +0.0326604] | synergy | Yes | +0.00140773 |

**Synergy** on both packs. The additive forecast missed.

The practical boundaries are ±0.002 on the first pack and ±0.002 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 512 examples. The starter averaged 0.691202 and the selection averaged 0.74148. Signed gain was +0.0502777 with a 95% paired interval of [+0.0419545, +0.0586008]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.dnn.accessory-metrics .grove/accessory-metrics-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L101) · [Held-out scores](../../../results/research-refits.jsonl#L101) · [Replication](../../../results/research-replication.jsonl#L101) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

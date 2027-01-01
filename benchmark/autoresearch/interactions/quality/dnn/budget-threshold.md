# Should a hotel ranker measure excess cost in budget-relative units?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Neural ranking and ads · `interactions.dnn.budget-threshold`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Travelers choose among hotel offers. Each option has a price and a quality estimate. The shopper’s usual nightly spend accompanies every offer. Price sensitivity can differ above and below that amount. Score the same sixteen candidates with a shared neural network. Represent price in budget units and test an extra projection for positive excess over budget. The excess uses the same units as the price input.

**Data** · Simulated choice data. Noisy utility with asymmetric price mismatch penalties and continuous quality scores. Input protocol shared with `transfer.dnn.price-band`.

**Evaluation** · A market with higher prices and budgets.

**Objective** · NDCG@10 ↑. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

A hinge isolates offers above budget. Expressing both price and the hinge in relative units may stabilize comparisons across budgets or obscure absolute costs.

Factor A switches on `budget_ratio`. Factor B switches on `price_hinge`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **NDCG@10 ↑**. Each of the 24 refits uses the same 512 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 121 | 0.575773 · 0.575142 | 0.575457 | 0.558499 – 0.566188 | 0.563006 |
| **B** ✓ | 169 | 0.658476 · 0.656225 | 0.65735 | 0.624412 – 0.669354 | 0.646483 |
| A | 121 | 0.571877 · 0.57108 | 0.571478 | 0.56282 – 0.567195 | 0.565371 |
| AB | 169 | 0.614376 · 0.612304 | 0.61334 | 0.576227 – 0.602654 | 0.588162 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.081893 on validation and +0.0834764 on test. It won 24 of 24 pairs. The 95% paired interval is [+0.0782239, +0.0887289]. The required gains were 0.002 and 0.002, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.0400312 | [-0.0422106, -0.0378518] | antagonism | Yes | -0.0440102 |
| First pack | -0.0606856 | [-0.0642703, -0.0571009] | antagonism | Yes | -0.0583211 |
| Replication | -0.0472258 | [-0.051958, -0.0424936] | antagonism | Yes | -0.0491312 |

**Antagonism** on both packs. The additive forecast missed.

The practical boundaries are ±0.002 on the first pack and ±0.002 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 512 examples. The starter averaged 0.607124 and the selection averaged 0.676584. Signed gain was +0.06946 with a 95% paired interval of [+0.0629191, +0.0760009]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.dnn.budget-threshold .grove/budget-threshold-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L102) · [Held-out scores](../../../results/research-refits.jsonl#L102) · [Replication](../../../results/research-replication.jsonl#L102) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

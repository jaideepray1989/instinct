# Should calendar-weighted grocery histories have fixed norm?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Generative retrieval · `interactions.gr.calendar-scale`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each household follows a weekly routine. A request includes its weekday and the weekday of every past order. Compare ways of aggregating purchases across days. Predict one group token and one conditional slot from twelve events. Keep the 64-item catalog and use full-catalog scoring. Increase the pooling logit of each weekday match by three. Independently rescale the pooled history to Euclidean norm five.

**Data** · Simulated sessions. Household-specific weekday preferences with substitutions and skipped shopping days. Input protocol shared with `transfer.gr.weekly`.

**Evaluation** · Changed shopping frequency alters the spacing of comparable orders.

**Objective** · NDCG@10 ↑. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The number of comparable weekdays varies by household. Normalization may stabilize the decoder across different match counts or remove an informative confidence signal.

Factor A switches on `weekday_match`. Factor B switches on `unit_norm`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **NDCG@10 ↑**. Each of the three refits uses the same 512 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 2,184 | 0.137618 · 0.142734 | 0.140176 | 0.166915 · 0.152407 · 0.15614 | 0.158487 |
| B | 2,184 | 0.13882 · 0.155208 | 0.147014 | 0.1766 · 0.164755 · 0.165 | 0.168785 |
| **A** ✓ | 2,184 | 0.689283 · 0.698756 | 0.694019 | 0.691059 · 0.699434 · 0.700257 | 0.696917 |
| AB | 2,184 | 0.684615 · 0.697899 | 0.691257 | 0.688846 · 0.686762 · 0.700498 | 0.692035 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.553843 on validation and +0.53843 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.507486, +0.569373]. The required gains were 0.002 and 0.002, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.0095997 | [-0.0570053, +0.0378059] | antagonism | No | -0.0027622 |
| Test | -0.0151791 | [-0.036739, +0.00638074] | antagonism | No | -0.0048813 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 512 examples. The starter averaged 0.16288 and the selection averaged 0.740568. Signed gain was +0.577688 with a 95% paired interval of [+0.572691, +0.582685]. **Confirmed with interval support**.

The replication contrast was -0.00339432 (antagonism). The interval does not resolve this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.gr.calendar-scale .grove/calendar-scale-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L108) · [Held-out scores](../../../results/research-refits.jsonl#L108) · [Replication](../../../results/research-replication.jsonl#L108) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

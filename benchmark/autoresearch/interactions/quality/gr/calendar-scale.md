# Should calendar-weighted grocery histories have fixed norm?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Generative retrieval · `interactions.gr.calendar-scale`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each household follows a weekly routine. A request includes its weekday and the weekday of every past order. Compare ways of aggregating purchases across days. Predict one group token and one conditional slot from twelve events. Keep the 64-item catalog and use full-catalog scoring. Increase the pooling logit of each weekday match by three. Independently rescale the pooled history to unit Euclidean norm.

**Data** · Simulated sessions. Household-specific weekday preferences with substitutions and skipped shopping days. Input protocol shared with `transfer.gr.weekly`.

**Evaluation** · Changed shopping frequency alters the spacing of comparable orders.

**Objective** · NDCG@10 ↑. Each architecture trains for 20 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The number of comparable weekdays varies by household. Normalization may stabilize the decoder across different match counts or remove an informative confidence signal.

Factor A switches on `weekday_match`. Factor B switches on `unit_norm`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **NDCG@10 ↑**. Each of the 24 refits uses the same 512 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 2,184 | 0.0955912 · 0.106169 | 0.10088 | 0.0885055 – 0.121114 | 0.10518 |
| B | 2,184 | 0.076263 · 0.0882974 | 0.0822802 | 0.0774295 – 0.116078 | 0.0935546 |
| **A** ✓ | 2,184 | 0.476791 · 0.524846 | 0.500819 | 0.460487 – 0.55006 | 0.513545 |
| AB | 2,184 | 0.330693 · 0.362395 | 0.346544 | 0.28759 – 0.395134 | 0.350809 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.399939 on validation and +0.408365 on test. It won 24 of 24 pairs. The 95% paired interval is [+0.400818, +0.415911]. The required gains were 0.002 and 0.002, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.135675 | [-0.248829, -0.0225209] | antagonism | Yes | -0.154275 |
| First pack | -0.15111 | [-0.159618, -0.142603] | antagonism | Yes | -0.162736 |
| Replication | -0.139882 | [-0.149147, -0.130617] | antagonism | Yes | -0.151337 |

**Antagonism** on both packs. The additive forecast missed.

The practical boundaries are ±0.002 on the first pack and ±0.002 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 512 examples. The starter averaged 0.104628 and the selection averaged 0.514807. Signed gain was +0.41018 with a 95% paired interval of [+0.39605, +0.424309]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.gr.calendar-scale .grove/calendar-scale-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L108) · [Held-out scores](../../../results/research-refits.jsonl#L108) · [Replication](../../../results/research-replication.jsonl#L108) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

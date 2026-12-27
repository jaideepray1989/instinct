# Does a last-event skip help transfer lesson transitions across subjects?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Generative retrieval · `interactions.gr.lesson-transfer`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Learners move through numbered lessons in one subject. They also review previous material. Compare sequence summaries for predicting the next subject and lesson number. Predict one group token and one conditional slot from twelve events. Keep the 64-item catalog and use full-catalog scoring. Add the last event to the history mean. Test an additional slot predictor whose logits are shared across all eight subject-specific heads.

**Data** · Simulated sessions. A progression through an eight-lesson cycle interrupted by review events. Input protocol shared with `search.gr.lessons`.

**Evaluation** · New students following the same curriculum.

**Objective** · NDCG@10 ↑. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Review visits blur order in the mean history. A direct path from the last event may expose a transition that a shared slot branch can learn across many courses.

Factor A switches on `last_skip`. Factor B switches on `shared_slots`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **NDCG@10 ↑**. Each of the three refits uses the same 512 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 2,184 | 0.48902 · 0.498948 | 0.493984 | 0.50521 · 0.506014 · 0.517821 | 0.509682 |
| B | 2,384 | 0.544068 · 0.557725 | 0.550897 | 0.580542 · 0.566327 · 0.599212 | 0.582027 |
| A | 2,184 | 0.851424 · 0.856355 | 0.85389 | 0.890874 · 0.888087 · 0.888509 | 0.889157 |
| **AB** ✓ | 2,384 | 0.855564 · 0.855529 | 0.855546 | 0.895311 · 0.892472 · 0.89141 | 0.893064 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.361562 on validation and +0.383383 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.361833, +0.404932]. The required gains were 0.002 and 0.002, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.055256 | [-0.110501, -1.06388e-05] | antagonism | No | +0.00165674 |
| Test | -0.0684379 | [-0.0969543, -0.0399214] | antagonism | Yes | +0.00390747 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 512 examples. The starter averaged 0.514227 and the selection averaged 0.880836. Signed gain was +0.366609 with a 95% paired interval of [+0.338244, +0.394974]. **Confirmed with interval support**.

The replication contrast was -0.0554477 (antagonism). The interval supports this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.gr.lesson-transfer .grove/lesson-transfer-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L109) · [Held-out scores](../../../results/research-refits.jsonl#L109) · [Replication](../../../results/research-replication.jsonl#L109) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

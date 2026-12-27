# Can shared slot features benefit from a save-weighted history?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Generative retrieval · `interactions.gr.save-transfer`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

A user browses widely but saves a smaller set of posts. Each event includes its action type. Choose how that information should enter the prediction of the next saved post. Predict one group token and one conditional slot from twelve events. Keep the 64-item catalog and use full-catalog scoring. Increase the pooling logit of a save by two. Add a common vector of slot logits to every group-specific slot prediction.

**Data** · Simulated sessions. Saves and views from a mixture of lasting preferences and unrelated browsing. Input protocol shared with `transfer.gr.intent-strength`.

**Evaluation** · An increase in casual browsing changes the mix of events.

**Objective** · NDCG@10 ↑. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Casual views dilute preference evidence for both tokens. A shared slot branch may learn common patterns faster after gating, or become redundant once saves dominate.

Factor A switches on `save_gate`. Factor B switches on `shared_slots`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **NDCG@10 ↑**. Each of the three refits uses the same 512 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 2,184 | 0.824561 · 0.81237 | 0.818466 | 0.654602 · 0.650511 · 0.622278 | 0.642464 |
| B | 2,384 | 0.850703 · 0.855686 | 0.853195 | 0.698228 · 0.692762 · 0.678416 | 0.689802 |
| A | 2,184 | 0.92071 · 0.913828 | 0.917269 | 0.848945 · 0.84314 · 0.847807 | 0.846631 |
| **AB** ✓ | 2,384 | 0.924385 · 0.918276 | 0.92133 | 0.852308 · 0.855943 · 0.855464 | 0.854572 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.102865 on validation and +0.212108 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.165758, +0.258458]. The required gains were 0.002 and 0.002, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.0306675 | [-0.134865, +0.0735302] | antagonism | No | +0.00406157 |
| Test | -0.0393967 | [-0.0631095, -0.015684] | antagonism | Yes | +0.00794126 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 512 examples. The starter averaged 0.613971 and the selection averaged 0.82252. Signed gain was +0.208549 with a 95% paired interval of [+0.172502, +0.244597]. **Confirmed with interval support**.

The replication contrast was -0.0380727 (antagonism). The interval supports this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.gr.save-transfer .grove/save-transfer-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L111) · [Held-out scores](../../../results/research-refits.jsonl#L111) · [Replication](../../../results/research-replication.jsonl#L111) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

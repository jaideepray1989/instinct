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

Scores use **NDCG@10 ↑**. Each of the 24 refits uses the same 512 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 2,184 | 0.824561 · 0.81237 | 0.818466 | 0.577435 – 0.633411 | 0.604969 |
| B | 2,384 | 0.850703 · 0.855686 | 0.853195 | 0.64005 – 0.667753 | 0.655443 |
| A | 2,184 | 0.92071 · 0.913828 | 0.917269 | 0.821095 – 0.836524 | 0.83022 |
| **AB** ✓ | 2,384 | 0.924385 · 0.918276 | 0.92133 | 0.828417 – 0.841753 | 0.835362 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.102865 on validation and +0.230393 on test. It won 24 of 24 pairs. The 95% paired interval is [+0.224911, +0.235875]. The required gains were 0.002 and 0.002, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.0306675 | [-0.134865, +0.0735302] | antagonism | No | +0.00406157 |
| First pack | -0.0453326 | [-0.049605, -0.0410601] | antagonism | Yes | +0.00514202 |
| Replication | -0.0306403 | [-0.0344339, -0.0268466] | antagonism | Yes | +0.00453646 |

**Antagonism** on both packs. The additive forecast missed.

The practical boundaries are ±0.002 on the first pack and ±0.002 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 512 examples. The starter averaged 0.644542 and the selection averaged 0.859405. Signed gain was +0.214863 with a 95% paired interval of [+0.209714, +0.220013]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.gr.save-transfer .grove/save-transfer-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L111) · [Held-out scores](../../../results/research-refits.jsonl#L111) · [Replication](../../../results/research-replication.jsonl#L111) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

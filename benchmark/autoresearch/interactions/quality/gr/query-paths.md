# Should a product query enter both history selection and the decoder?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Generative retrieval · `interactions.gr.query-paths`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

A search specifies a category. The shopper tends to buy a different brand within each category. Use the request and their past purchases to predict the next category and brand. Predict one group token and one conditional slot from twelve events. Keep the 64-item catalog and use full-catalog scoring. Increase the pooling logit of same-category purchases by three. Test a separate path that adds the query embedding to the pooled history.

**Data** · Simulated sessions. One preferred brand per user and category with intermittent alternative purchases. Input protocol shared with `transfer.gr.query-history`.

**Evaluation** · More categories compete for space in the history.

**Objective** · NDCG@10 ↑. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Selecting matching purchases should sharpen brand evidence. Injecting the category embedding also helps group prediction but may overpower the selected brand features.

Factor A switches on `category_match`. Factor B switches on `query_skip`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **NDCG@10 ↑**. Each of the three refits uses the same 512 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 2,184 | 0.572827 · 0.589621 | 0.581224 | 0.215951 · 0.206002 · 0.208678 | 0.21021 |
| B | 2,184 | 0.59593 · 0.636683 | 0.616306 | 0.546756 · 0.524041 · 0.555027 | 0.541942 |
| **A** ✓ | 2,184 | 0.905619 · 0.906485 | 0.906052 | 0.776821 · 0.776141 · 0.778498 | 0.777153 |
| AB | 2,184 | 0.885233 · 0.903519 | 0.894376 | 0.827238 · 0.823228 · 0.826093 | 0.82552 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.324828 on validation and +0.566943 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.553871, +0.580015]. The required gains were 0.002 and 0.002, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.0467582 | [-0.0883116, -0.00520486] | antagonism | Yes | -0.0116758 |
| Test | -0.283365 | [-0.318486, -0.248244] | antagonism | Yes | +0.0483665 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 512 examples. The starter averaged 0.210853 and the selection averaged 0.799437. Signed gain was +0.588584 with a 95% paired interval of [+0.574884, +0.602283]. **Confirmed with interval support**.

The replication contrast was -0.292219 (antagonism). The interval supports this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.gr.query-paths .grove/query-paths-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L110) · [Held-out scores](../../../results/research-refits.jsonl#L110) · [Replication](../../../results/research-replication.jsonl#L110) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

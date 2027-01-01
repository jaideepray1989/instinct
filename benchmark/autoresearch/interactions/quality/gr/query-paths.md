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

Scores use **NDCG@10 ↑**. Each of the 24 refits uses the same 512 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 2,184 | 0.572827 · 0.589621 | 0.581224 | 0.209837 – 0.257553 | 0.235354 |
| B | 2,184 | 0.59593 · 0.636683 | 0.616306 | 0.525524 – 0.576578 | 0.55637 |
| **A** ✓ | 2,184 | 0.905619 · 0.906485 | 0.906052 | 0.768643 – 0.786424 | 0.777718 |
| AB | 2,184 | 0.885233 · 0.903519 | 0.894376 | 0.813563 – 0.832364 | 0.822508 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.324828 on validation and +0.542364 on test. It won 24 of 24 pairs. The 95% paired interval is [+0.537443, +0.547286]. The required gains were 0.002 and 0.002, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.0467582 | [-0.0883116, -0.00520486] | antagonism | Yes | -0.0116758 |
| First pack | -0.276227 | [-0.281813, -0.270641] | antagonism | Yes | +0.0447896 |
| Replication | -0.282801 | [-0.28861, -0.276991] | antagonism | Yes | +0.0329162 |

**Antagonism** on both packs. The additive forecast missed.

The practical boundaries are ±0.002 on the first pack and ±0.002 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 512 examples. The starter averaged 0.238401 and the selection averaged 0.816421. Signed gain was +0.57802 with a 95% paired interval of [+0.571734, +0.584306]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.gr.query-paths .grove/query-paths-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L110) · [Held-out scores](../../../results/research-refits.jsonl#L110) · [Replication](../../../results/research-replication.jsonl#L110) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

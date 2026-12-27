# Should a reliability gate precede viewer–media feature products?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Neural ranking and ads · `interactions.dnn.media-routing`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

A viewer profile, image and caption each supply four coordinates. An ingestion flag marks which source passed review. Choose a way to combine the two modalities. Score the same sixteen candidates with a shared neural network. Zero the unreliable embedding and add a projection of coordinate products between the viewer and each modality. Routing applies before computing products.

**Data** · Simulated choice data. One informative modality and one noisy modality per candidate with an observed reliability flag. Input protocol shared with `transfer.dnn.creative`.

**Evaluation** · The distribution of reliable modalities changes.

**Objective** · NDCG@10 ↑. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

A route can suppress the noisy modality but leaves the network to infer viewer agreement. Products may help most when computed only on trusted embeddings.

Factor A switches on `route`. Factor B switches on `similarity`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **NDCG@10 ↑**. Each of the three refits uses the same 512 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 361 | 0.524621 · 0.497142 | 0.510881 | 0.403736 · 0.399416 · 0.416488 | 0.406547 |
| B | 577 | 0.589845 · 0.566815 | 0.57833 | 0.434887 · 0.440729 · 0.456363 | 0.443993 |
| A | 361 | 0.600094 · 0.594136 | 0.597115 | 0.572416 · 0.572679 · 0.569875 | 0.571657 |
| **AB** ✓ | 577 | 0.672894 · 0.666371 | 0.669632 | 0.658827 · 0.660604 · 0.658936 | 0.659456 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.158751 on validation and +0.252909 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.229165, +0.276653]. The required gains were 0.002 and 0.002, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.00506884 | [-0.0267907, +0.0369284] | synergy | No | +0.0725174 |
| Test | +0.0503531 | [+0.0393225, +0.0613837] | synergy | Yes | +0.0877993 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 512 examples. The starter averaged 0.408803 and the selection averaged 0.670876. Signed gain was +0.262073 with a 95% paired interval of [+0.196311, +0.327835]. **Confirmed with interval support**.

The replication contrast was -0.0161658 (antagonism). The interval does not resolve this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.dnn.media-routing .grove/media-routing-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L104) · [Held-out scores](../../../results/research-refits.jsonl#L104) · [Replication](../../../results/research-replication.jsonl#L104) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

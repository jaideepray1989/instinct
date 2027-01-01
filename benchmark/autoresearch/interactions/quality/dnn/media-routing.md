# Should a reliability gate precede viewer–media feature products?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Neural ranking and ads · `interactions.dnn.media-routing`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

A viewer profile, image and caption each supply four coordinates. An ingestion flag marks which source passed review. Choose a way to combine the two modalities. Score the same sixteen candidates with a shared neural network. Zero the unreliable embedding and add a shared projection of the summed viewer–modality coordinate products. Routing applies before computing products.

**Data** · Simulated choice data. One informative modality and one noisy modality per candidate with an observed reliability flag. Input protocol shared with `transfer.dnn.creative`.

**Evaluation** · The distribution of reliable modalities changes.

**Objective** · NDCG@10 ↑. Each architecture trains for 48 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

A route can suppress the noisy modality but leaves the network to infer viewer agreement. Products may help most when computed only on trusted embeddings.

Factor A switches on `route`. Factor B switches on `similarity`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **NDCG@10 ↑**. Each of the 24 refits uses the same 512 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 361 | 0.47002 · 0.477496 | 0.473758 | 0.371966 – 0.455284 | 0.418791 |
| B | 481 | 0.546783 · 0.549951 | 0.548367 | 0.512287 – 0.533382 | 0.524218 |
| A | 361 | 0.527349 · 0.535218 | 0.531283 | 0.472391 – 0.573218 | 0.528291 |
| **AB** ✓ | 481 | 0.666692 · 0.669911 | 0.668302 | 0.649224 – 0.665669 | 0.656773 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.194544 on validation and +0.237982 on test. It won 24 of 24 pairs. The 95% paired interval is [+0.229254, +0.246709]. The required gains were 0.002 and 0.002, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.0624099 | [+0.060244, +0.0645758] | synergy | Yes | +0.119935 |
| First pack | +0.0230556 | [+0.0156174, +0.0304939] | synergy | Yes | +0.128483 |
| Replication | +0.0260129 | [+0.0156133, +0.0364124] | synergy | Yes | +0.141904 |

**Synergy** on both packs. The additive forecast missed.

The practical boundaries are ±0.002 on the first pack and ±0.002 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 512 examples. The starter averaged 0.418534 and the selection averaged 0.684291. Signed gain was +0.265758 with a 95% paired interval of [+0.259322, +0.272193]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.dnn.media-routing .grove/media-routing-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L104) · [Held-out scores](../../../results/research-refits.jsonl#L104) · [Replication](../../../results/research-replication.jsonl#L104) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

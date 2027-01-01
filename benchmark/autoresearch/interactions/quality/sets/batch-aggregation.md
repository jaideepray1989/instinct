# Can element gates protect extreme pooling against noisy measurements?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Set models · `interactions.sets.batch-aggregation`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Classify unordered batches of twelve parts from four readings each. Only the pass or fail label for the whole batch is available. Apply a learned sigmoid gate to each part's hidden vector and compare channelwise maximum with mean pooling over the batch.

**Data** · Simulated inspections. Half the batches in expectation contain one jointly shifted part. Input protocol shared with `search.sets.batch-defect`.

**Evaluation** · Public test batches sampled independently under the same inspection conditions.

**Objective** · Log loss ↓. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Max pooling can preserve a single defective part but also amplifies benign extremes. A learned gate may suppress isolated deviations more effectively before max than before mean pooling.

Factor A switches on `gate`. Factor B switches on `max_pool`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the 24 refits uses the same 512 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 226 | 0.362133 · 0.390147 | 0.37614 | 0.329283 – 0.448512 | 0.390171 |
| B | 226 | 0.122844 · 0.168559 | 0.145702 | 0.0983871 – 0.165878 | 0.121601 |
| A | 1,282 | 0.263288 · 0.340059 | 0.301673 | 0.2455 – 0.373028 | 0.307274 |
| **AB** ✓ | 1,282 | 0.114879 · 0.147665 | 0.131272 | 0.0807612 – 0.115454 | 0.096114 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.244868 on validation and +0.294057 on test. It won 24 of 24 pairs. The 95% paired interval is [+0.28401, +0.304104]. The required gains were 0.0037614 and 0.00390171, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.0600366 | [-0.451928, +0.331855] | antagonism | No | +0.01443 |
| First pack | -0.0574105 | [-0.0652606, -0.0495605] | antagonism | Yes | +0.0254868 |
| Replication | -0.0531765 | [-0.0573514, -0.0490016] | antagonism | Yes | +0.0175131 |

**Antagonism** on both packs. The additive forecast missed.

The practical boundaries are ±0.00390171 on the first pack and ±0.00374877 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 512 examples. The starter averaged 0.374877 and the selection averaged 0.139511. Signed gain was +0.235367 with a 95% paired interval of [+0.227472, +0.243261]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.sets.batch-aggregation .grove/batch-aggregation-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L114) · [Held-out scores](../../../results/research-refits.jsonl#L114) · [Replication](../../../results/research-replication.jsonl#L114) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

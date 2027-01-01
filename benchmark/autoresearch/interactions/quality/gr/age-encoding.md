# Does a learned clock add value after time decay?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Generative retrieval · `interactions.gr.age-encoding`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The last twelve visits may span days or months. The current shopping need is temporary. Each event includes its age in days. Choose a small decoder that retains ranking quality. Predict one group token and one conditional slot from twelve events. Keep the 64-item catalog and use full-catalog scoring. Reduce each event's pooling logit by 0.4 per day of age. Also test adding a learned linear projection of log(1 + age) to each event.

**Data** · Simulated sessions. Independent inter-visit gaps and a short-lived shopping need superimposed on older activity. Input protocol shared with `transfer.gr.uneven-time`.

**Evaluation** · The distribution of time between visits changes.

**Objective** · NDCG@10 ↑. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Decay changes which store visits contribute. An age embedding may retain information about absolute staleness that normalized weights discard.

Factor A switches on `age_decay`. Factor B switches on `clock_embedding`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **NDCG@10 ↑**. Each of the 24 refits uses the same 512 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 2,184 | 0.527779 · 0.537406 | 0.532593 | 0.320167 – 0.373388 | 0.351369 |
| B | 2,232 | 0.421969 · 0.426532 | 0.424251 | 0.238831 – 0.318338 | 0.280706 |
| **A** ✓ | 2,184 | 0.704143 · 0.72238 | 0.713262 | 0.588896 – 0.621732 | 0.604648 |
| AB | 2,232 | 0.681177 · 0.701507 | 0.691342 | 0.574538 – 0.611611 | 0.593736 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.180669 on validation and +0.253279 on test. It won 24 of 24 pairs. The 95% paired interval is [+0.248329, +0.25823]. The required gains were 0.002 and 0.002, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.0864226 | [+0.040954, +0.131891] | synergy | Yes | -0.0219193 |
| First pack | +0.0597498 | [+0.0514781, +0.0680215] | synergy | Yes | -0.0109126 |
| Replication | +0.0575542 | [+0.0522939, +0.0628145] | synergy | Yes | -0.00985702 |

**Synergy** on both packs. The additive forecast missed.

The practical boundaries are ±0.002 on the first pack and ±0.002 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 512 examples. The starter averaged 0.357576 and the selection averaged 0.613891. Signed gain was +0.256315 with a 95% paired interval of [+0.25183, +0.2608]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.gr.age-encoding .grove/age-encoding-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L107) · [Held-out scores](../../../results/research-refits.jsonl#L107) · [Replication](../../../results/research-replication.jsonl#L107) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

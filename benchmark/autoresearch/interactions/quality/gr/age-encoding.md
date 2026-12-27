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

Scores use **NDCG@10 ↑**. Each of the three refits uses the same 512 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 2,184 | 0.527779 · 0.537406 | 0.532593 | 0.369062 · 0.3736 · 0.365792 | 0.369485 |
| B | 2,232 | 0.421969 · 0.426532 | 0.424251 | 0.307688 · 0.303957 · 0.293202 | 0.301616 |
| **A** ✓ | 2,184 | 0.704143 · 0.72238 | 0.713262 | 0.602124 · 0.613055 · 0.600203 | 0.605127 |
| AB | 2,232 | 0.681177 · 0.701507 | 0.691342 | 0.592539 · 0.600047 · 0.590947 | 0.594511 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.180669 on validation and +0.235643 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.227271, +0.244014]. The required gains were 0.002 and 0.002, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.0864226 | [+0.040954, +0.131891] | synergy | Yes | -0.0219193 |
| Test | +0.0572529 | [+0.0428522, +0.0716536] | synergy | Yes | -0.0106162 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 512 examples. The starter averaged 0.342781 and the selection averaged 0.581897. Signed gain was +0.239116 with a 95% paired interval of [+0.220827, +0.257404]. **Confirmed with interval support**.

The replication contrast was +0.0616074 (synergy). The interval supports this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.gr.age-encoding .grove/age-encoding-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L107) · [Held-out scores](../../../results/research-refits.jsonl#L107) · [Replication](../../../results/research-replication.jsonl#L107) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

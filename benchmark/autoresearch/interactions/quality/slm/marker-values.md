# Can token salience and a one-step value shift work together?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Small language models · `interactions.slm.marker-values`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

A single marker appears at a varying position among distractors. Recover the symbol immediately after it. The final symbol never carries the answer by construction. Learn a scalar pooling score for each token. Separately shift the value stream one position toward the start, filling the last value with zeros.

**Data** · Simulated 16-token contexts with a known prediction rule. Input protocol shared with `search.slm.marked`.

**Evaluation** · Fresh markers and independent distractors.

**Objective** · Log loss ↓. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Weighted pooling can identify a marker without representing what follows it. A large joint gain with weak single effects would support separating selection from value transport.

Factor A switches on `salience`. Factor B switches on `next_value`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 1,280 | 1.91416 · 1.89298 | 1.90357 | 1.90036 · 1.90362 · 1.8845 | 1.89616 |
| B | 1,280 | 1.90932 · 1.88869 | 1.89901 | 1.89414 · 1.89657 · 1.86888 | 1.88653 |
| A | 1,305 | 1.95535 · 1.92359 | 1.93947 | 1.95286 · 1.93309 · 1.9417 | 1.94255 |
| **AB** ✓ | 1,305 | 0.000557822 · 0.000505275 | 0.000531548 | 0.00215659 · 0.00144481 · 0.000518759 | 0.00137338 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +1.90304 on validation and +1.89479 on test. It won 3 of 3 pairs. The 95% paired interval is [+1.87103, +1.91854]. The required gains were 0.0190357 and 0.0189616, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +1.93437 | [+1.73634, +2.1324] | synergy | Yes | +1.89847 |
| Test | +1.93155 | [+1.90368, +1.95941] | synergy | Yes | +1.88516 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 1.93536 and the selection averaged 0.000427295. Signed gain was +1.93493 with a 95% paired interval of [+1.92302, +1.94684]. **Confirmed with interval support**.

The replication contrast was +1.95084 (synergy). The interval supports this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.slm.marker-values .grove/marker-values-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L122) · [Held-out scores](../../../results/research-refits.jsonl#L122) · [Replication](../../../results/research-replication.jsonl#L122) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

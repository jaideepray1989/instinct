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

Scores use **Log loss ↓**. Each of the 24 refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 1,280 | 1.91416 · 1.89298 | 1.90357 | 1.89834 – 1.95449 | 1.92032 |
| B | 1,280 | 1.90932 · 1.88869 | 1.89901 | 1.88306 – 1.94604 | 1.90745 |
| A | 1,305 | 1.95535 · 1.92359 | 1.93947 | 1.90915 – 1.9928 | 1.94657 |
| **AB** ✓ | 1,305 | 0.000557815 · 0.000505275 | 0.000531545 | 0.000181502 – 0.000874808 | 0.000508372 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +1.90304 on validation and +1.91981 on test. It won 24 of 24 pairs. The 95% paired interval is [+1.91351, +1.92611]. The required gains were 0.0190357 and 0.0192032, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +1.93437 | [+1.73634, +2.1324] | synergy | Yes | +1.89847 |
| First pack | +1.9332 | [+1.92441, +1.94199] | synergy | Yes | +1.90694 |
| Replication | +1.9484 | [+1.94129, +1.95552] | synergy | Yes | +1.91804 |

**Synergy** on both packs. The additive forecast missed.

The practical boundaries are ±0.0192032 on the first pack and ±0.0192797 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 1.92797 and the selection averaged 0.00120855. Signed gain was +1.92676 with a 95% paired interval of [+1.9208, +1.93273]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.slm.marker-values .grove/marker-values-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L122) · [Held-out scores](../../../results/research-refits.jsonl#L122) · [Replication](../../../results/research-replication.jsonl#L122) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

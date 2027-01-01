# Does query matching require a shifted value stream?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Small language models · `interactions.slm.key-alignment`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

A stream contains distinct keys, each followed by one random value. The last token repeats a key. Predict its associated value with no external lookup table. Score earlier keys by scaled dot product with the final token. Independently shift values left one position so each key can supply its successor.

**Data** · Simulated 16-token contexts with a known prediction rule. Input protocol shared with `transfer.slm.binding`.

**Evaluation** · More distinct key-value pairs precede the query.

**Objective** · Log loss ↓. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

An earlier occurrence of the query identifies a position. Shifting values tests whether that match becomes useful only when the selected position can deliver its neighbor.

Factor A switches on `match_query`. Factor B switches on `next_value`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the 24 refits uses the same 768 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 1,448 | 1.9118 · 1.89056 | 1.90118 | 1.84426 – 1.8954 | 1.87227 |
| B | 1,448 | 1.90333 · 1.88591 | 1.89462 | 1.83599 – 1.88616 | 1.86501 |
| A | 1,448 | 2.0924 · 2.08649 | 2.08944 | 2.05808 – 2.09483 | 2.0797 |
| **AB** ✓ | 1,448 | 0.00168658 · 0.00171607 | 0.00170133 | 0.00124087 – 0.00238972 | 0.0016491 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +1.89948 on validation and +1.87062 on test. It won 24 of 24 pairs. The 95% paired interval is [+1.86542, +1.87582]. The required gains were 0.0190118 and 0.0187227, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +2.08118 | [+2.06772, +2.09464] | synergy | Yes | +1.89292 |
| First pack | +2.07078 | [+2.06614, +2.07543] | synergy | Yes | +1.86336 |
| Replication | +2.06993 | [+2.06654, +2.07332] | synergy | Yes | +1.8641 |

**Synergy** on both packs. The additive forecast missed.

The practical boundaries are ±0.0187227 on the first pack and ±0.0187585 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 768 examples. The starter averaged 1.87585 and the selection averaged 0.00168522. Signed gain was +1.87417 with a 95% paired interval of [+1.8674, +1.88093]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.slm.key-alignment .grove/key-alignment-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L121) · [Held-out scores](../../../results/research-refits.jsonl#L121) · [Replication](../../../results/research-replication.jsonl#L121) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

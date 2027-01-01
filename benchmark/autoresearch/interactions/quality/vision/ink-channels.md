# Does channel recalibration depend on color information?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Computer vision · `interactions.vision.ink-channels`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Classify RGB handwriting scans as one of ten digits. Ink tint correlates with digit class during training, and the palette can change at deployment. Replicate the channel mean across the three input planes. The separate recalibration path balances input channels before grayscale conversion and gates 7×7 convolution features using global averages.

**Data** · UCI optical digits via scikit-learn load_digits, fixed stratified scan partitions. Simulate two opposing ink tints correlated with digit parity. Input protocol shared with `transfer.vision.ink-tint`.

**Evaluation** · The dominant relationship between tint and digit parity reverses in the test collection.

**Objective** · Log loss ↓. Each architecture trains for 48 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

A learned channel gate can specialize in tint as well as stroke patterns. Compare its gain with and without chromatic variation to identify reliance on the changing palette.

Factor A switches on `gray`. Factor B switches on `channel_gate`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the 24 refits uses the same 399 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| **base** ✓ | 5,014 | 0.36706 · 0.383914 | 0.375487 | 1.06074 – 2.41737 | 1.51349 |
| B | 5,170 | 0.473275 · 0.491155 | 0.482215 | 0.294672 – 0.439984 | 0.371274 |
| A | 5,014 | 0.383196 · 0.507515 | 0.445355 | 0.271983 – 0.459997 | 0.340797 |
| AB | 5,170 | 0.473275 · 0.491156 | 0.482215 | 0.294672 – 0.439984 | 0.371312 |

**Starter retained** · The locked model's signed gain over the starter was -0 on validation and +0 on test. It won 0 of 24 pairs. The 95% paired interval is [+0, +0]. The required gains were 0.00375487 and 0.0151349, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.0698686 | [-0.612871, +0.752608] | synergy | No | -0.0368598 |
| First pack | -1.17273 | [-1.31599, -1.02947] | antagonism | Yes | -0.0305152 |
| Replication | -1.10358 | [-1.22129, -0.985873] | antagonism | Yes | -0.022743 |

**Antagonism** on both packs. The additive forecast missed.

The practical boundaries are ±0.0151349 on the first pack and ±0.0143507 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 399 examples. The starter averaged 1.43507 and the selection averaged 1.43507. Signed gain was +0 with a 95% paired interval of [+0, +0]. **Starter retained**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.vision.ink-channels .grove/ink-channels-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L137) · [Held-out scores](../../../results/research-refits.jsonl#L137) · [Replication](../../../results/research-replication.jsonl#L137) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

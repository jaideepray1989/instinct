# Does a global channel gate depend on color information?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Computer vision · `interactions.vision.ink-channels`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Classify RGB handwriting scans as one of ten digits. Ink tint correlates with digit class during training, and the palette can change at deployment. Replicate the channel mean across the three input planes. Independently gate each first-layer feature map using a learned function of global channel averages.

**Data** · UCI optical digits via scikit-learn load_digits, fixed stratified scan partitions. Simulate two opposing ink tints correlated with digit parity. Input protocol shared with `transfer.vision.ink-tint`.

**Evaluation** · The dominant relationship between tint and digit parity reverses in the test collection.

**Objective** · Log loss ↓. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

A learned channel gate can specialize in tint as well as stroke patterns. Compare its gain with and without chromatic variation to identify reliance on the changing palette.

Factor A switches on `gray`. Factor B switches on `channel_gate`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 399 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 3,574 | 0.280208 · 0.252334 | 0.266271 | 1.2009 · 1.04774 · 1.30452 | 1.18439 |
| B | 3,730 | 0.34547 · 0.283958 | 0.314714 | 1.20173 · 1.13272 · 1.32553 | 1.21999 |
| **A** ✓ | 3,574 | 0.273232 · 0.2553 | 0.264266 | 0.244266 · 0.31568 · 0.259511 | 0.273152 |
| AB | 3,730 | 0.321975 · 0.29744 | 0.309708 | 0.291191 · 0.274713 · 0.33813 | 0.301344 |

**Below confirmation criteria** · The locked model's signed gain over the starter was +0.00200486 on validation and +0.911236 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.510449, +1.31202]. The required gains were 0.00266271 and 0.0118439, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.0030016 | [-0.168753, +0.174757] | synergy | No | -0.0454415 |
| Test | +0.00740921 | [-0.24799, +0.262809] | additive | No | -0.0281924 |

The additive forecast matched the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 399 examples. The starter averaged 1.25613 and the selection averaged 0.301185. Signed gain was +0.954948 with a 95% paired interval of [+0.431918, +1.47798]. **Below confirmation criteria**.

The replication contrast was +0.157992 (synergy). The interval does not resolve this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.vision.ink-channels .grove/ink-channels-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L137) · [Held-out scores](../../../results/research-refits.jsonl#L137) · [Replication](../../../results/research-replication.jsonl#L137) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

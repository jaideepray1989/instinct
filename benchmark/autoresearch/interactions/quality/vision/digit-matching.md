# Does tower normalization change the value of a symmetric pair comparison?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Computer vision · `interactions.vision.digit-matching`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Given two distinct handwritten scans, decide whether they show the same digit. Use a shared encoder and only binary pair labels. Rescale each scan embedding to norm four and replace the signed difference between embeddings with its absolute value before classification.

**Data** · UCI optical digits via scikit-learn load_digits, fixed stratified scan partitions. Balanced same-digit and different-digit pairs within each split. Input protocol shared with `search.vision.scan-pairs`.

**Evaluation** · Public pairs from held-out scans. No training image can appear in an evaluation pair.

**Objective** · Log loss ↓. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Absolute differences remove arbitrary scan ordering. Unit norms may make those distances more comparable or remove useful information about stroke strength.

Factor A switches on `unit_norm`. Factor B switches on `symmetric`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the 24 refits uses the same 798 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 2,210 | 0.438537 · 0.462794 | 0.450666 | 0.410371 – 0.55597 | 0.473223 |
| B | 2,210 | 0.330418 · 0.378893 | 0.354655 | 0.317527 – 0.398473 | 0.357405 |
| A | 2,210 | 0.380461 · 0.399784 | 0.390123 | 0.350929 – 0.439071 | 0.389774 |
| **AB** ✓ | 2,210 | 0.348434 · 0.356577 | 0.352505 | 0.309884 – 0.387776 | 0.34312 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.0981605 on validation and +0.130103 on test. It won 24 of 24 pairs. The 95% paired interval is [+0.117946, +0.14226]. The required gains were 0.00450666 and 0.00473223, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.0583933 | [-0.283283, +0.166496] | antagonism | No | +0.00214982 |
| First pack | -0.069163 | [-0.0841872, -0.0541389] | antagonism | Yes | +0.0142854 |
| Replication | -0.0707212 | [-0.0860801, -0.0553624] | antagonism | Yes | +0.00645135 |

**Antagonism** on both packs. The additive forecast missed.

The practical boundaries are ±0.00473223 on the first pack and ±0.00472022 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 798 examples. The starter averaged 0.472022 and the selection averaged 0.339762. Signed gain was +0.13226 with a 95% paired interval of [+0.115815, +0.148706]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.vision.digit-matching .grove/digit-matching-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L134) · [Held-out scores](../../../results/research-refits.jsonl#L134) · [Replication](../../../results/research-replication.jsonl#L134) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

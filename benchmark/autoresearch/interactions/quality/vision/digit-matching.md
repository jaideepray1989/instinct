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

Scores use **Log loss ↓**. Each of the three refits uses the same 798 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 2,210 | 0.438537 · 0.462794 | 0.450666 | 0.36628 · 0.415838 · 0.438548 | 0.406889 |
| B | 2,210 | 0.330418 · 0.378893 | 0.354655 | 0.312809 · 0.328452 · 0.284112 | 0.308458 |
| A | 2,210 | 0.380461 · 0.399784 | 0.390123 | 0.332224 · 0.326118 · 0.408172 | 0.355505 |
| **AB** ✓ | 2,210 | 0.348434 · 0.356577 | 0.352505 | 0.302502 · 0.288697 · 0.271429 | 0.287543 |

**Confirmed** · The locked model's signed gain over the starter was +0.0981605 on validation and +0.119346 on test. It won 3 of 3 pairs. The 95% paired interval is [-0.0101015, +0.248793]. The required gains were 0.00450666 and 0.00406889, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.0583933 | [-0.283283, +0.166496] | antagonism | No | +0.00214982 |
| Test | -0.0304695 | [-0.0730819, +0.0121429] | antagonism | No | +0.0209146 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 798 examples. The starter averaged 0.439268 and the selection averaged 0.297966. Signed gain was +0.141302 with a 95% paired interval of [+0.111965, +0.170638]. **Confirmed with interval support**.

The replication contrast was -0.075927 (antagonism). The interval does not resolve this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.vision.digit-matching .grove/digit-matching-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L134) · [Held-out scores](../../../results/research-refits.jsonl#L134) · [Replication](../../../results/research-replication.jsonl#L134) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

# Does masking padded positions change the value of a local convolution?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Small language models · `interactions.slm.call-boundary`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

At the end of a non-keyword identifier, predict whether the next significant token is an opening parenthesis. Use up to 24 bytes of this line through the name, left padded with zeros. The sample balances the two classes. Exclude zero padding from the pooled mean and apply a three-byte convolution with GELU before pooling. The convolution still sees the line boundary.

**Data** · Python sources from 12 modules in scikit-learn 1.8.0. File lists are in language.py. Input protocol shared with `transfer.slm.call`.

**Evaluation** · Separate files from metrics, preprocessing, model selection and tree packages. Short prefixes can recur across files.

**Objective** · Log loss ↓. Each architecture trains for 16 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Padding length can reveal where a name occurs on its line. Masking the readout may protect short names from dilution while retaining local boundary cues in the convolution.

Factor A switches on `ignore_pad`. Factor B switches on `local_conv`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the 24 refits uses the same 2,048 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 7,010 | 0.670144 · 0.666949 | 0.668547 | 0.66448 – 0.685882 | 0.676746 |
| **B** ✓ | 8,762 | 0.659085 · 0.654972 | 0.657028 | 0.664267 – 0.692198 | 0.674174 |
| A | 7,010 | 0.676276 · 0.665662 | 0.670969 | 0.662838 – 0.691168 | 0.679105 |
| AB | 8,762 | 0.662108 · 0.656119 | 0.659113 | 0.664945 – 0.699034 | 0.675163 |

**Below confirmation criteria** · The locked model's signed gain over the starter was +0.0115184 on validation and +0.0025712 on test. It won 18 of 24 pairs. The 95% paired interval is [+0.000550897, +0.00459149]. The required gains were 0.00668547 and 0.00676746, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.000337541 | [-0.034886, +0.0355611] | additive | No | -0.00208491 |
| First pack | +0.0013706 | [+0.000413223, +0.00232798] | additive | Yes | -0.000989075 |
| Replication | +0.00068069 | [-0.00169686, +0.00305824] | additive | Yes | -0.000273434 |

**Additive** on both packs. The additive forecast matched.

The practical boundaries are ±0.00676746 on the first pack and ±0.00677203 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 2,048 examples. The starter averaged 0.677203 and the selection averaged 0.674529. Signed gain was +0.00267385 with a 95% paired interval of [-0.000414548, +0.00576226]. **Below confirmation criteria**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.slm.call-boundary .grove/call-boundary-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L118) · [Held-out scores](../../../results/research-refits.jsonl#L118) · [Replication](../../../results/research-replication.jsonl#L118) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

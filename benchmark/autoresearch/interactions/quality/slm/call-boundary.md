# Does masking padded positions change the value of a local convolution?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Small language models · `interactions.slm.call-boundary`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

At the end of a non-keyword identifier, predict whether the next significant token is an opening parenthesis. Use up to 24 bytes of this line through the name, left padded with zeros. The sample balances the two classes. Exclude zero padding from the pooled mean and add a three-byte residual convolution before pooling. The convolution still sees the line boundary.

**Data** · Python sources from 12 modules in scikit-learn 1.8.0. File lists are in language.py. Input protocol shared with `transfer.slm.call`.

**Evaluation** · Separate files from metrics, preprocessing, model selection and tree packages. Short prefixes can recur across files.

**Objective** · Log loss ↓. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Padding length can reveal where a name occurs on its line. Masking the readout may protect short names from dilution while retaining local boundary cues in the convolution.

Factor A switches on `ignore_pad`. Factor B switches on `local_conv`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 2,048 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 7,010 | 0.640774 · 0.609537 | 0.625156 | 0.635984 · 0.629726 · 0.613722 | 0.626477 |
| B | 8,762 | 0.621852 · 0.599057 | 0.610455 | 0.548505 · 0.550077 · 0.582503 | 0.560362 |
| A | 7,010 | 0.640473 · 0.598382 | 0.619428 | 0.641197 · 0.628618 · 0.614428 | 0.628081 |
| **AB** ✓ | 8,762 | 0.573827 · 0.587987 | 0.580907 | 0.550411 · 0.541432 · 0.55671 | 0.549517 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.0442485 on validation and +0.0769599 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.0339135, +0.120006]. The required gains were 0.00625156 and 0.00626477, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.0238191 | [-0.279916, +0.327554] | synergy | No | +0.0295474 |
| Test | +0.0124478 | [-0.0182354, +0.043131] | synergy | No | +0.0108442 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 2,048 examples. The starter averaged 0.638594 and the selection averaged 0.572224. Signed gain was +0.0663701 with a 95% paired interval of [+0.0375631, +0.0951771]. **Confirmed with interval support**.

The replication contrast was +0.0131526 (synergy). The interval does not resolve this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.slm.call-boundary .grove/call-boundary-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L118) · [Held-out scores](../../../results/research-refits.jsonl#L118) · [Replication](../../../results/research-replication.jsonl#L118) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

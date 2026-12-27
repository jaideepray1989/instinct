# Does learned token weighting complement a recency bias?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Small language models · `interactions.slm.token-mixture`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Given 24 observed token categories, predict the next category among name, keyword, literal, opening delimiter, closing delimiter and other operator. Preserve the coarse vocabulary and ignore comments. Replace uniform pooling with learned scalar content scores, a linear bias of 0.25 per position toward the end of the prefix, or their sum before softmax.

**Data** · Python sources from 12 modules in scikit-learn 1.8.0. File lists are in language.py. Input protocol shared with `search.slm.token-kind`.

**Evaluation** · Separate files from metrics, preprocessing, model selection and tree packages. Short prefixes can recur across files.

**Objective** · Log loss ↓. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

A content scorer can emphasize delimiters anywhere in the prefix. Recency may help it ignore closures from earlier expressions or suppress useful distant context.

Factor A switches on `salience`. Factor B switches on `recency`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 2,048 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 1,142 | 1.50937 · 1.50638 | 1.50788 | 1.54767 · 1.54363 · 1.54844 | 1.54658 |
| **B** ✓ | 1,142 | 1.34365 · 1.35473 | 1.34919 | 1.38556 · 1.34175 · 1.36814 | 1.36515 |
| A | 1,167 | 1.51863 · 1.50698 | 1.51281 | 1.55059 · 1.54968 · 1.55011 | 1.55013 |
| AB | 1,167 | 1.37846 · 1.41348 | 1.39597 | 1.45061 · 1.42287 · 1.42303 | 1.43217 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.158689 on validation and +0.181429 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.131989, +0.230868]. The required gains were 0.0150788 and 0.0154658, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.0418559 | [-0.248892, +0.16518] | antagonism | No | -0.0467842 |
| Test | -0.0634683 | [-0.0907615, -0.0361751] | antagonism | Yes | -0.067018 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 2,048 examples. The starter averaged 1.54784 and the selection averaged 1.39791. Signed gain was +0.149931 with a 95% paired interval of [+0.10982, +0.190042]. **Confirmed with interval support**.

The replication contrast was -0.0524985 (antagonism). The interval does not resolve this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.slm.token-mixture .grove/token-mixture-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L124) · [Held-out scores](../../../results/research-refits.jsonl#L124) · [Replication](../../../results/research-replication.jsonl#L124) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

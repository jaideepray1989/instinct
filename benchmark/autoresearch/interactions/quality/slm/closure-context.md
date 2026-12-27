# When predicting a closing bracket, should local pairs favor the end of a line?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Small language models · `interactions.slm.closure-context`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Given up to 24 bytes on this line before a closing delimiter, left padded with zeros, predict round, square or curly. Contexts end before the symbol. Each type contributes equally to the sample. Add a residual projection of consecutive bytes and replace uniform pooling with softmax weights increasing by 0.25 log units per position.

**Data** · Python sources from 12 modules in scikit-learn 1.8.0. File lists are in language.py. Input protocol shared with `transfer.slm.delimiter`.

**Evaluation** · Separate files from metrics, preprocessing, model selection and tree packages. Short prefixes can recur across files.

**Objective** · Log loss ↓. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Neighboring bytes identify indexing and call syntax. A recency bias may amplify the relevant pair in a short expression but suppress a distant opener.

Factor A switches on `bigrams`. Factor B switches on `recency`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 516 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 7,043 | 0.750018 · 0.730126 | 0.740072 | 0.829314 · 0.831081 · 0.838021 | 0.832805 |
| B | 7,043 | 0.736853 · 0.77281 | 0.754831 | 0.881046 · 0.882189 · 0.876592 | 0.879942 |
| **A** ✓ | 8,219 | 0.646584 · 0.627034 | 0.636809 | 0.778737 · 0.791843 · 0.788158 | 0.786246 |
| AB | 8,219 | 0.744428 · 0.76975 | 0.757089 | 0.899887 · 0.887628 · 0.86743 | 0.884982 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.103263 on validation and +0.0465592 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.0307834, +0.062335]. The required gains were 0.00740072 and 0.00832805, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.105521 | [-0.175257, -0.0357848] | antagonism | Yes | -0.12028 |
| Test | -0.0515988 | [-0.0902504, -0.0129472] | antagonism | Yes | -0.0987357 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 516 examples. The starter averaged 0.848043 and the selection averaged 0.860437. Signed gain was -0.0123933 with a 95% paired interval of [-0.117345, +0.092558]. **Regressed**.

The replication contrast was +0.0394066 (synergy). The interval does not resolve this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.slm.closure-context .grove/closure-context-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L119) · [Held-out scores](../../../results/research-refits.jsonl#L119) · [Replication](../../../results/research-replication.jsonl#L119) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

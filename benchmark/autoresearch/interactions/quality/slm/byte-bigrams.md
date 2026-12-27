# Do bigrams add value when the last byte has a direct path?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Small language models · `interactions.slm.byte-bigrams`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Predict the next Python source byte from the last 24 bytes, including comments and whitespace. Values above 127 share class 128. Start with mean-pooled byte embeddings. Add a learned projection of adjacent embeddings and a direct last-byte path to the pooled vector.

**Data** · Python sources from 12 modules in scikit-learn 1.8.0. File lists are in language.py. Input protocol shared with `search.slm.byte`.

**Evaluation** · Separate files from metrics, preprocessing, model selection and tree packages. Short prefixes can recur across files.

**Objective** · Log loss ↓. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The final byte is often ambiguous after whitespace. A larger bigram gain with the skip would support combining local transitions with an explicit boundary signal.

Factor A switches on `bigrams`. Factor B switches on `last_skip`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 2,048 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 8,153 | 3.21071 · 3.19111 | 3.20091 | 3.14683 · 3.16891 · 3.13803 | 3.15126 |
| B | 8,153 | 2.89694 · 2.94043 | 2.91869 | 2.85932 · 2.90613 · 2.85041 | 2.87195 |
| A | 9,329 | 3.22063 · 3.19386 | 3.20724 | 3.15982 · 3.16987 · 3.15126 | 3.16032 |
| **AB** ✓ | 9,329 | 2.84562 · 2.82475 | 2.83518 | 2.7883 · 2.84803 · 2.79834 | 2.81156 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.365726 on validation and +0.3397 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.292947, +0.386453]. The required gains were 0.0320091 and 0.0315126, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.0898411 | [-0.273517, +0.453199] | synergy | No | +0.0835053 |
| Test | +0.0694576 | [+0.0372132, +0.101702] | synergy | Yes | +0.0603971 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 2,048 examples. The starter averaged 3.21849 and the selection averaged 2.87015. Signed gain was +0.348334 with a 95% paired interval of [+0.31299, +0.383678]. **Confirmed with interval support**.

The replication contrast was +0.097749 (synergy). The interval supports this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.slm.byte-bigrams .grove/byte-bigrams-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L117) · [Held-out scores](../../../results/research-refits.jsonl#L117) · [Replication](../../../results/research-replication.jsonl#L117) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

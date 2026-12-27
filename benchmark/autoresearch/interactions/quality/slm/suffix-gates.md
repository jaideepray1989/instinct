# Can per-character gates improve an endpoint-conditioned spelling model?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Small language models · `interactions.slm.suffix-gates`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Predict the next lowercase letter within an identifier after observing at least three characters. Encode only its prefix, truncated on the left to 24 bytes and padded on the left with zeros. Test a learned sigmoid gate for each symbol and an elementwise product of the prefix mean with the final embedding added to the mean.

**Data** · Python sources from 12 modules in scikit-learn 1.8.0. File lists are in language.py. Input protocol shared with `transfer.slm.suffix`.

**Evaluation** · Separate files from metrics, preprocessing, model selection and tree packages. Short prefixes can recur across files.

**Objective** · Log loss ↓. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Multiplying the pooled prefix by the last character couples stem and suffix evidence. A gate could hide padding and common stem characters or weaken the endpoint twice.

Factor A switches on `symbol_gate`. Factor B switches on `end_product`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 2,048 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 7,802 | 2.84667 · 2.84752 | 2.84709 | 2.85286 · 2.84706 · 2.88705 | 2.86232 |
| **B** ✓ | 7,802 | 2.55556 · 2.58179 | 2.56867 | 2.67503 · 2.63774 · 2.66287 | 2.65854 |
| A | 8,058 | 2.84856 · 2.84109 | 2.84482 | 2.86065 · 2.85144 · 2.89152 | 2.86787 |
| AB | 8,058 | 2.80606 · 2.80332 | 2.80469 | 2.74493 · 2.77872 · 2.70894 | 2.7442 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.27842 on validation and +0.203779 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.144986, +0.262572]. The required gains were 0.0284709 and 0.0286232, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.238286 | [-0.369456, -0.107116] | antagonism | Yes | -0.236016 |
| Test | -0.0801103 | [-0.2043, +0.0440796] | antagonism | No | -0.0856543 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 2,048 examples. The starter averaged 2.89759 and the selection averaged 2.73001. Signed gain was +0.16758 with a 95% paired interval of [+0.123474, +0.211685]. **Confirmed with interval support**.

The replication contrast was -0.109305 (antagonism). The interval supports this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.slm.suffix-gates .grove/suffix-gates-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L123) · [Held-out scores](../../../results/research-refits.jsonl#L123) · [Replication](../../../results/research-replication.jsonl#L123) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

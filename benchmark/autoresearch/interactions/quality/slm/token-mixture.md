# Does a last-token skip complement a recency bias?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Small language models · `interactions.slm.token-mixture`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Given 24 observed token categories, predict the next category among name, keyword, literal, opening delimiter, closing delimiter and other operator. Preserve the coarse vocabulary and ignore comments. Add the last token embedding directly to the pooled vector. Independently bias pooling logits by 0.5 per position toward the end of the prefix.

**Data** · Python sources from 12 modules in scikit-learn 1.8.0. File lists are in language.py. Input protocol shared with `search.slm.token-kind`.

**Evaluation** · Separate files from metrics, preprocessing, model selection and tree packages. Short prefixes can recur across files.

**Objective** · Log loss ↓. Each architecture trains for 48 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Both paths emphasize recent syntax. A direct skip preserves the last token exactly, whereas recency also carries evidence from its neighbors.

Factor A switches on `last_skip`. Factor B switches on `recency`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the 24 refits uses the same 2,048 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 1,142 | 1.51921 · 1.51762 | 1.51842 | 1.54438 – 1.56835 | 1.55412 |
| B | 1,142 | 1.25463 · 1.29575 | 1.27519 | 1.23069 – 1.31927 | 1.27435 |
| A | 1,142 | 1.15489 · 1.20158 | 1.17824 | 1.14892 – 1.19766 | 1.16947 |
| **AB** ✓ | 1,142 | 1.1549 · 1.1898 | 1.17235 | 1.14333 – 1.18523 | 1.16138 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.346062 on validation and +0.392747 on test. It won 24 of 24 pairs. The 95% paired interval is [+0.389199, +0.396295]. The required gains were 0.0151842 and 0.0155412, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.237346 | [-0.583599, +0.108907] | antagonism | No | +0.00588375 |
| First pack | -0.271682 | [-0.280621, -0.262743] | antagonism | Yes | +0.00809462 |
| Replication | -0.266575 | [-0.276535, -0.256614] | antagonism | Yes | +0.0111695 |

**Antagonism** on both packs. The additive forecast missed.

The practical boundaries are ±0.0155412 on the first pack and ±0.0155992 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 2,048 examples. The starter averaged 1.55992 and the selection averaged 1.17841. Signed gain was +0.381503 with a 95% paired interval of [+0.378047, +0.384958]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.slm.token-mixture .grove/token-mixture-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L124) · [Held-out scores](../../../results/research-refits.jsonl#L124) · [Replication](../../../results/research-replication.jsonl#L124) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

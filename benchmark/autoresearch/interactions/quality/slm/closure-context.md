# Can maximum pooling preserve local cues for closing brackets?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Small language models · `interactions.slm.closure-context`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Given up to 24 bytes on this line before a closing delimiter, left padded with zeros, predict round, square or curly. Contexts end before the symbol. Each type contributes equally to the sample. Add a residual projection of consecutive bytes. Independently switch the readout from a mean to a channelwise maximum.

**Data** · Python sources from 12 modules in scikit-learn 1.8.0. File lists are in language.py. Input protocol shared with `transfer.slm.delimiter`.

**Evaluation** · Separate files from metrics, preprocessing, model selection and tree packages. Short prefixes can recur across files.

**Objective** · Log loss ↓. Each architecture trains for 24 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

A rare opener or call prefix can be diluted by the rest of the line. A maximum could preserve strong pair features or favor a distracting earlier expression.

Factor A switches on `bigrams`. Factor B switches on `max_pool`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the 24 refits uses the same 516 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 7,043 | 0.993272 · 1.00361 | 0.99844 | 0.976762 – 1.03944 | 1.0023 |
| B | 7,043 | 1.05202 · 1.00537 | 1.0287 | 0.83977 – 1.08698 | 0.97119 |
| A | 8,219 | 0.935523 · 0.983127 | 0.959325 | 0.899697 – 1.03531 | 0.974285 |
| **AB** ✓ | 8,219 | 0.815459 · 0.732584 | 0.774021 | 0.646549 – 0.967937 | 0.809302 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.224419 on validation and +0.192994 on test. It won 24 of 24 pairs. The 95% paired interval is [+0.158562, +0.227427]. The required gains were 0.0099844 and 0.010023, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.215559 | [-0.251368, +0.682486] | synergy | No | +0.185304 |
| First pack | +0.133878 | [+0.113485, +0.15427] | synergy | Yes | +0.161888 |
| Replication | +0.0714015 | [+0.0417837, +0.101019] | synergy | Yes | +0.0745242 |

**Synergy** on both packs. The additive forecast missed.

The practical boundaries are ±0.010023 on the first pack and ±0.0101382 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 516 examples. The starter averaged 1.01382 and the selection averaged 0.906537. Signed gain was +0.107279 with a 95% paired interval of [+0.0659435, +0.148615]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.slm.closure-context .grove/closure-context-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L119) · [Held-out scores](../../../results/research-refits.jsonl#L119) · [Replication](../../../results/research-replication.jsonl#L119) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

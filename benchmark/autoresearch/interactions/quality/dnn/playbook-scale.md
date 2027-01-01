# Does per-query channel normalization make a linear playbook ranker competitive?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Neural ranking and ads · `interactions.dnn.playbook-scale`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

A new technical question has fourteen candidate playbooks and one relevant result. Each candidate has three simulated overlap scores and two semantic similarity scores. Choose a small network that assigns probabilities over the entire candidate list. Normalize each input channel by its root mean square across the fourteen candidates. Separately remove the SiLU activation from the shared scorer.

**Data** · Simulated search slates. Five noisy channels measure lexical and semantic matches. Channel scales vary across queries. Validation favors lexical scores more than training. Input protocol shared with `search.dnn.support-search`.

**Evaluation** · Fresh queries with stronger semantic scales and weaker lexical scales.

**Objective** · Log loss ↓. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Channel scales differ across queries and splits. Normalizing each channel may let a linear scorer combine lexical and semantic evidence more reliably.

Factor A switches on `rms_norm`. Factor B switches on `linear`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the 24 refits uses the same 512 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 169 | 1.59571 · 1.62231 | 1.60901 | 1.67428 – 1.93163 | 1.75421 |
| B | 169 | 1.5524 · 1.53387 | 1.54314 | 1.61151 – 1.7084 | 1.65524 |
| A | 169 | 1.35293 · 1.35497 | 1.35395 | 1.37063 – 1.59001 | 1.38845 |
| **AB** ✓ | 169 | 1.35273 · 1.35348 | 1.3531 | 1.37094 – 1.39057 | 1.37641 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.255907 on validation and +0.377803 on test. It won 24 of 24 pairs. The 95% paired interval is [+0.35103, +0.404575]. The required gains were 0.0160901 and 0.0175421, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.0650258 | [-0.343568, +0.213516] | antagonism | No | +0.000846148 |
| First pack | -0.0869192 | [-0.102792, -0.071046] | antagonism | Yes | +0.0120467 |
| Replication | -0.0968083 | [-0.11532, -0.0782963] | antagonism | Yes | +0.00298067 |

**Antagonism** on both packs. The additive forecast missed.

The practical boundaries are ±0.0175421 on the first pack and ±0.0178063 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 512 examples. The starter averaged 1.78063 and the selection averaged 1.44758. Signed gain was +0.333047 with a 95% paired interval of [+0.307913, +0.358181]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.dnn.playbook-scale .grove/playbook-scale-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L105) · [Held-out scores](../../../results/research-refits.jsonl#L105) · [Replication](../../../results/research-replication.jsonl#L105) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

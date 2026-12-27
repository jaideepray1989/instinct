# Does story density help more when each hidden feature is compared with its slate maximum?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Neural ranking and ads · `interactions.dnn.story-density`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each story has a three-dimensional topic vector and a personal relevance estimate. The slate may include several stories covering one event. Readers value distinct coverage. Score the same sixteen candidates with a shared neural network. Add a soft count of neighboring topics using a Gaussian kernel. Test subtracting the slate maximum of each hidden feature before applying SiLU.

**Data** · Simulated choice data. A mixture of independent stories and noisy versions of one event with diminishing novelty. Input protocol shared with `transfer.dnn.novelty`.

**Evaluation** · More stories originate from the same event.

**Objective** · NDCG@10 ↑. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

A local neighbor count describes repeated coverage. Relative hidden activations could calibrate that count against the rest of the slate or suppress it when many items repeat.

Factor A switches on `density`. Factor B switches on `context_max`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **NDCG@10 ↑**. Each of the three refits uses the same 512 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 145 | 0.619352 · 0.618147 | 0.618749 | 0.58101 · 0.57995 · 0.576751 | 0.579237 |
| B | 145 | 0.617265 · 0.615372 | 0.616318 | 0.582746 · 0.585032 · 0.580147 | 0.582641 |
| **A** ✓ | 193 | 0.676978 · 0.683735 | 0.680357 | 0.714027 · 0.713074 · 0.719393 | 0.715498 |
| AB | 193 | 0.654642 · 0.647825 | 0.651234 | 0.699553 · 0.659649 · 0.723014 | 0.694072 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.0616077 on validation and +0.136261 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.122534, +0.149988]. The required gains were 0.002 and 0.002, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.026692 | [-0.108558, +0.0551738] | antagonism | No | -0.0291229 |
| Test | -0.0248303 | [-0.100102, +0.0504413] | antagonism | No | -0.0214259 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 512 examples. The starter averaged 0.583611 and the selection averaged 0.722127. Signed gain was +0.138516 with a 95% paired interval of [+0.124066, +0.152965]. **Confirmed with interval support**.

The replication contrast was -0.0422019 (antagonism). The interval does not resolve this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.dnn.story-density .grove/story-density-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L106) · [Held-out scores](../../../results/research-refits.jsonl#L106) · [Replication](../../../results/research-replication.jsonl#L106) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

# Do absolute positions help max pooling anticipate indentation?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Small language models · `interactions.slm.indent-layout`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Read the last 24 bytes of one nonempty line. Predict whether indentation decreases, holds or increases on the next nonempty line. All three classes have equal weight in the supplied sample. Multiply embeddings by learned position gains with exponential decay at rate 0.22 per step back from the end. Independently switch the readout from the mean to the maximum of each channel.

**Data** · Python sources from 12 modules in scikit-learn 1.8.0. File lists are in language.py. Input protocol shared with `search.slm.indent`.

**Evaluation** · Separate files from metrics, preprocessing, model selection and tree packages. Short prefixes can recur across files.

**Objective** · Log loss ↓. Each architecture trains for 32 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Max pooling preserves strong whitespace or punctuation responses but discards location. A larger position gain under max pooling would indicate that placement helps interpret these peaks.

Factor A switches on `position`. Factor B switches on `max_pool`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the 24 refits uses the same 2,046 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 7,043 | 1.06927 · 1.04386 | 1.05656 | 1.01851 – 1.06498 | 1.04009 |
| B | 7,043 | 1.06285 · 1.02272 | 1.04279 | 0.901725 – 1.11967 | 1.03157 |
| A | 7,619 | 1.0269 · 0.990457 | 1.00868 | 0.942752 – 1.0586 | 1.01426 |
| **AB** ✓ | 7,619 | 0.813353 · 0.821246 | 0.817299 | 0.771084 – 0.997015 | 0.872711 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.239265 on validation and +0.167376 on test. It won 24 of 24 pairs. The 95% paired interval is [+0.146683, +0.188069]. The required gains were 0.0105656 and 0.0104009, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.177603 | [-0.197631, +0.552836] | synergy | No | +0.19138 |
| First pack | +0.133031 | [+0.11425, +0.151811] | synergy | Yes | +0.141545 |
| Replication | +0.131875 | [+0.116334, +0.147415] | synergy | Yes | +0.130436 |

**Synergy** on both packs. The additive forecast missed.

The practical boundaries are ±0.0104009 on the first pack and ±0.010538 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 2,046 examples. The starter averaged 1.0538 and the selection averaged 0.888608. Signed gain was +0.165197 with a 95% paired interval of [+0.147362, +0.183031]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.slm.indent-layout .grove/indent-layout-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L120) · [Held-out scores](../../../results/research-refits.jsonl#L120) · [Replication](../../../results/research-replication.jsonl#L120) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

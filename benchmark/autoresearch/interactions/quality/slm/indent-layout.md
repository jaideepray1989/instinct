# Do absolute positions help max pooling anticipate indentation?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Small language models · `interactions.slm.indent-layout`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Read the last 24 bytes of one nonempty line. Predict whether indentation decreases, holds or increases on the next nonempty line. All three classes have equal weight in the supplied sample. Multiply embeddings by learned position-specific gains. Independently switch the readout from the mean to the maximum of each channel.

**Data** · Python sources from 12 modules in scikit-learn 1.8.0. File lists are in language.py. Input protocol shared with `search.slm.indent`.

**Evaluation** · Separate files from metrics, preprocessing, model selection and tree packages. Short prefixes can recur across files.

**Objective** · Log loss ↓. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Max pooling preserves strong whitespace or punctuation responses but discards location. A larger position gain under max pooling would indicate that placement helps interpret these peaks.

Factor A switches on `position`. Factor B switches on `max_pool`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 2,046 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 7,043 | 0.986653 · 0.916915 | 0.951784 | 0.964826 · 1.01078 · 0.998887 | 0.991498 |
| B | 7,043 | 1.04988 · 0.866019 | 0.957947 | 0.983248 · 0.847127 · 0.937858 | 0.922745 |
| **A** ✓ | 7,619 | 0.930311 · 0.831612 | 0.880961 | 0.923254 · 0.952952 · 0.959819 | 0.945341 |
| AB | 7,619 | 0.994557 · 0.844831 | 0.919694 | 0.927189 · 0.830661 · 0.881621 | 0.879823 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.0708226 on validation and +0.0461566 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.0208546, +0.0714586]. The required gains were 0.00951784 and 0.00991498, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.0325693 | [-0.433395, +0.368256] | antagonism | No | -0.0387326 |
| Test | -0.00323534 | [-0.0853262, +0.0788555] | additive | No | +0.0429212 |

The additive forecast matched the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 2,046 examples. The starter averaged 0.976122 and the selection averaged 0.94753. Signed gain was +0.0285917 with a 95% paired interval of [+0.00585468, +0.0513286]. **Confirmed**.

The replication contrast was +0.00910721 (additive). The interval does not resolve this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.slm.indent-layout .grove/indent-layout-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L120) · [Held-out scores](../../../results/research-refits.jsonl#L120) · [Replication](../../../results/research-replication.jsonl#L120) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

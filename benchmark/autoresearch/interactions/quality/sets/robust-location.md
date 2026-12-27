# Should a bounded sensor encoder estimate offsets from the coordinate median?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Set models · `interactions.sets.robust-location`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Predict a two-dimensional location from seventeen unordered sensor readings. Faulty sensors are present and their identities are unknown. Predict offsets from the coordinatewise median and test a smooth bound of two on encoder inputs. Apply the bound after subtracting any reference location.

**Data** · Simulated sensor clusters with independent Gaussian errors and occasional large outliers. Input protocol shared with `transfer.sets.contaminated`.

**Evaluation** · A larger proportion of nodes malfunction with a shared directional bias.

**Objective** · RMSE ↓. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Bounding absolute readings can suppress legitimate position variation. A median baseline moves that bound onto residuals, where large values are more likely to mark a malfunction.

Factor A switches on `median_skip`. Factor B switches on `clip`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 512 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 162 | 0.173758 · 0.167755 | 0.170756 | 0.633661 · 0.591535 · 0.603952 | 0.609716 |
| B | 162 | 0.201097 · 0.194639 | 0.197868 | 0.422109 · 0.417744 · 0.415897 | 0.418583 |
| **A** ✓ | 162 | 0.0598092 · 0.059964 | 0.0598866 | 0.0959913 · 0.0933112 · 0.0974617 | 0.0955881 |
| AB | 162 | 0.0602757 · 0.0601774 | 0.0602265 | 0.0993729 · 0.0983637 · 0.101009 | 0.0995819 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.11087 on validation and +0.514128 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.46245, +0.565805]. The required gains were 0.00170756 and 0.00609716, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.0267718 | [+0.0254887, +0.0280549] | synergy | Yes | -0.000339951 |
| Test | -0.195127 | [-0.240592, -0.149662] | antagonism | Yes | -0.00399384 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 512 examples. The starter averaged 0.592993 and the selection averaged 0.112535. Signed gain was +0.480459 with a 95% paired interval of [+0.463843, +0.497074]. **Confirmed with interval support**.

The replication contrast was -0.210392 (antagonism). The interval supports this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.sets.robust-location .grove/robust-location-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L116) · [Held-out scores](../../../results/research-refits.jsonl#L116) · [Replication](../../../results/research-replication.jsonl#L116) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

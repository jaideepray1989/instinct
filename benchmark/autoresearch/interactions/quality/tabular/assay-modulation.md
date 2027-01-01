# Does normalization help assay-dependent gating in a small cultivar classifier?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Tabular models · `interactions.tabular.assay-modulation`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Assign one of three cultivar labels to each wine sample using all thirteen standardized chemical measurements. Apply layer normalization to the hidden preactivations and modulate each with a sigmoid gate computed directly from the thirteen measurements.

**Data** · scikit-learn Wine, 178 samples, stratified 60/20/20 split. Input protocol shared with `search.tabular.cultivar`.

**Evaluation** · Public test partition from the same collection. Each pack samples 90% of these held-out rows, rounded down, without replacement. Packs can overlap.

**Objective** · Log loss ↓. Each architecture trains for 16 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Normalization reduces variation in hidden magnitudes. Input-conditioned gates may restore information about assay strength or overfit uncommon combinations in a small sample.

Factor A switches on `layer_norm`. Factor B switches on `assay_gate`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the 24 refits uses the same 32 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 411 | 0.361186 · 0.4319 | 0.396543 | 0.345685 – 0.579266 | 0.450068 |
| B | 747 | 0.503609 · 0.583874 | 0.543742 | 0.471023 – 0.685436 | 0.572924 |
| **A** ✓ | 411 | 0.325226 · 0.344344 | 0.334785 | 0.21847 – 0.402441 | 0.324969 |
| AB | 747 | 0.45471 · 0.510331 | 0.482521 | 0.360914 – 0.534151 | 0.466261 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.0617584 on validation and +0.125099 on test. It won 24 of 24 pairs. The 95% paired interval is [+0.113059, +0.137138]. The required gains were 0.00396543 and 0.00450068, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.000537336 | [-0.171766, +0.170691] | additive | No | -0.147736 |
| First pack | -0.0184351 | [-0.024736, -0.0121341] | antagonism | Yes | -0.141292 |
| Replication | -0.0202343 | [-0.0242642, -0.0162044] | antagonism | Yes | -0.149049 |

**Antagonism** on both packs. The additive forecast missed.

The practical boundaries are ±0.00450068 on the first pack and ±0.00433729 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 32 examples. The starter averaged 0.433729 and the selection averaged 0.311854. Signed gain was +0.121875 with a 95% paired interval of [+0.110404, +0.133347]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.tabular.assay-modulation .grove/assay-modulation-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L126) · [Held-out scores](../../../results/research-refits.jsonl#L126) · [Replication](../../../results/research-replication.jsonl#L126) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

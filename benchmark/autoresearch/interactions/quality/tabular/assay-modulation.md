# Does normalization help assay-dependent gating in a small cultivar classifier?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Tabular models · `interactions.tabular.assay-modulation`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Assign one of three cultivar labels to each wine sample using all thirteen standardized chemical measurements. Apply layer normalization to the hidden preactivations and modulate each with a sigmoid gate computed directly from the thirteen measurements.

**Data** · scikit-learn Wine, 178 samples, stratified 60/20/20 split. Input protocol shared with `search.tabular.cultivar`.

**Evaluation** · Public test partition from the same collection. Each pack samples 90% of these held-out rows, rounded down, without replacement. Packs can overlap.

**Objective** · Log loss ↓. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Normalization reduces variation in hidden magnitudes. Input-conditioned gates may restore information about assay strength or overfit uncommon combinations in a small sample.

Factor A switches on `layer_norm`. Factor B switches on `assay_gate`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 32 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 411 | 0.0744743 · 0.0616539 | 0.0680641 | 0.0383692 · 0.0342691 · 0.0299983 | 0.0342122 |
| B | 747 | 0.0863699 · 0.0785192 | 0.0824445 | 0.0321889 · 0.0341966 · 0.0258534 | 0.0307463 |
| **A** ✓ | 411 | 0.054973 · 0.0545863 | 0.0547797 | 0.0723201 · 0.0486554 · 0.0321067 | 0.0510274 |
| AB | 747 | 0.0511948 · 0.0616613 | 0.056428 | 0.0479142 · 0.0407676 · 0.0337748 | 0.0408188 |

**Regressed** · The locked model's signed gain over the starter was +0.0132844 on validation and -0.0168152 on test. It won 0 of 3 pairs. The 95% paired interval is [-0.0567094, +0.023079]. The required gains were 0.000680641 and 0.000342122, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.0127321 | [-0.0246464, +0.0501105] | synergy | No | -0.00164836 |
| Test | +0.00674268 | [-0.0232039, +0.0366892] | synergy | No | -0.0100725 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 32 examples. The starter averaged 0.0321052 and the selection averaged 0.0427928. Signed gain was -0.0106877 with a 95% paired interval of [-0.0353815, +0.0140062]. **Regressed**.

The replication contrast was -0.00423796 (antagonism). The interval supports this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.tabular.assay-modulation .grove/assay-modulation-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L126) · [Held-out scores](../../../results/research-refits.jsonl#L126) · [Replication](../../../results/research-replication.jsonl#L126) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

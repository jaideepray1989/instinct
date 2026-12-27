# Does blockwise rescaling reduce the need for missingness embeddings?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Tabular models · `interactions.tabular.panel-coverage`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Classify a specimen from thirty standardized measurements arranged in three blocks of ten. A second channel marks the available readings. Divide each block by its observed fraction, floored at one quarter. Separately add a learned hidden projection of the missingness indicators.

**Data** · scikit-learn Wisconsin diagnostic breast cancer, 569 samples, stratified 60/20/20 split. Simulated missing entries, one in five on average in development. Input protocol shared with `transfer.tabular.panel-outage`.

**Evaluation** · An entire measurement block occasionally fails alongside isolated omissions.

**Objective** · Log loss ↓. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Rescaling restores input magnitude when part of a panel fails. The embedding may still be useful for identifying which measurements are absent, especially for complete outages.

Factor A switches on `block_scale`. Factor B switches on `missing_embed`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 114 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| **base** ✓ | 794 | 0.0763372 · 0.0723641 | 0.0743506 | 0.109795 · 0.106588 · 0.101796 | 0.106059 |
| B | 1,514 | 0.0857223 · 0.0835396 | 0.0846309 | 0.131894 · 0.178764 · 0.145093 | 0.151917 |
| A | 794 | 0.0778439 · 0.071198 | 0.0745209 | 0.114098 · 0.110467 · 0.111269 | 0.111945 |
| AB | 1,514 | 0.0795922 · 0.076363 | 0.0779776 | 0.137141 · 0.172486 · 0.146112 | 0.151913 |

**Starter retained** · The locked model's signed gain over the starter was -0 on validation and +0 on test. It won 0 of 3 pairs. The 95% paired interval is [+0, +0]. The required gains were 0.000743506 and 0.00106059, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.00682365 | [-0.00350825, +0.0171555] | synergy | No | -0.00345666 |
| Test | +0.00588907 | [-0.00896255, +0.0207407] | synergy | No | -0.0399685 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 114 examples. The starter averaged 0.0909904 and the selection averaged 0.0909904. Signed gain was +0 with a 95% paired interval of [+0, +0]. **Starter retained**.

The replication contrast was +0.00327337 (synergy). The interval does not resolve this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.tabular.panel-coverage .grove/panel-coverage-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L127) · [Held-out scores](../../../results/research-refits.jsonl#L127) · [Replication](../../../results/research-replication.jsonl#L127) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

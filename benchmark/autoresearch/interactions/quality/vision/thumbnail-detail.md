# Does bilinear upsampling reduce the work of a residual image decoder?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Computer vision · `interactions.vision.thumbnail-detail`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Restore all 64 intensities of an 8×8 digit from the 4×4 grid of nonoverlapping block averages. Switch from nearest-neighbor to bilinear interpolation and add an optional path from the upsampled thumbnail directly to the predicted image.

**Data** · UCI optical digits via scikit-learn load_digits, fixed stratified scan partitions. The input is a 4×4 block average. Input protocol shared with `search.vision.thumbnail`.

**Evaluation** · Public held-out scans from the same population.

**Objective** · RMSE ↓. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The shortcut passes interpolation errors directly to the output. Smoothing block edges may simplify residual prediction at the cost of softening narrow strokes.

Factor A switches on `bilinear`. Factor B switches on `residual`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 399 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 229 | 0.209814 · 0.214405 | 0.21211 | 0.215886 · 0.208386 · 0.209929 | 0.2114 |
| **B** ✓ | 229 | 0.203264 · 0.20285 | 0.203057 | 0.205129 · 0.18865 · 0.198409 | 0.197396 |
| A | 229 | 0.216568 · 0.229914 | 0.223241 | 0.229178 · 0.214552 · 0.218151 | 0.220627 |
| AB | 229 | 0.208458 · 0.205513 | 0.206985 | 0.210532 · 0.196235 · 0.20002 | 0.202262 |

**Confirmed** · The locked model's signed gain over the starter was +0.00905294 on validation and +0.0140046 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.00163764, +0.0263715]. The required gains were 0.0021211 and 0.002114, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.00720286 | [-0.0644951, +0.0789008] | synergy | No | -0.00392837 |
| Test | +0.00436038 | [-0.00817292, +0.0168937] | synergy | No | -0.00486645 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 399 examples. The starter averaged 0.207518 and the selection averaged 0.191667. Signed gain was +0.0158518 with a 95% paired interval of [-0.00109412, +0.0327978]. **Confirmed**.

The replication contrast was +0.00293993 (synergy). The interval does not resolve this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.vision.thumbnail-detail .grove/thumbnail-detail-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L140) · [Held-out scores](../../../results/research-refits.jsonl#L140) · [Replication](../../../results/research-replication.jsonl#L140) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

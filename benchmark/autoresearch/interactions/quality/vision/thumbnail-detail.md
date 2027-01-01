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

Scores use **RMSE ↓**. Each of the 24 refits uses the same 399 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 229 | 0.209814 · 0.214405 | 0.21211 | 0.201366 – 0.218437 | 0.208806 |
| **B** ✓ | 229 | 0.203264 · 0.20285 | 0.203057 | 0.193404 – 0.209944 | 0.199881 |
| A | 229 | 0.216568 · 0.229914 | 0.223241 | 0.204288 – 0.232439 | 0.217024 |
| AB | 229 | 0.208458 · 0.205513 | 0.206985 | 0.19388 – 0.212962 | 0.202488 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.00905295 on validation and +0.00892501 on test. It won 22 of 24 pairs. The 95% paired interval is [+0.00629861, +0.0115514]. The required gains were 0.0021211 and 0.00208806, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.00720285 | [-0.064495, +0.0789007] | synergy | No | -0.00392837 |
| First pack | +0.00561071 | [+0.00363232, +0.0075891] | synergy | Yes | -0.00260666 |
| Replication | +0.00496302 | [+0.00336175, +0.00656428] | synergy | Yes | -0.00277571 |

**Synergy** on both packs. The additive forecast missed.

The practical boundaries are ±0.00208806 on the first pack and ±0.00208231 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 399 examples. The starter averaged 0.208231 and the selection averaged 0.201382. Signed gain was +0.00684965 with a 95% paired interval of [+0.00421833, +0.00948096]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.vision.thumbnail-detail .grove/thumbnail-detail-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L140) · [Held-out scores](../../../results/research-refits.jsonl#L140) · [Replication](../../../results/research-replication.jsonl#L140) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

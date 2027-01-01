# Does centering help a radial feature separate elongated from round clouds?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Set models · `interactions.sets.cloud-origin`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Distinguish round from elongated objects using 24 unordered planar detections. The object center and camera orientation are unavailable. Subtract the cloud centroid and add a learned projection of eight Gaussian basis functions of point radius. Radius is measured in whichever coordinate frame the encoder receives.

**Data** · Simulated rotated elliptical and isotropic Gaussian clouds of comparable overall size. Input protocol shared with `transfer.sets.geometry`.

**Evaluation** · The camera origin changes and the long axes cover unfamiliar orientations.

**Objective** · Log loss ↓. Each architecture trains for 48 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Radius from the camera origin confounds position and shape. Centering may make radial spread informative across unfamiliar viewing angles.

Factor A switches on `center`. Factor B switches on `radius`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the 24 refits uses the same 512 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 162 | 0.555852 · 0.531429 | 0.54364 | 0.989375 – 1.49132 | 1.18326 |
| B | 450 | 0.528235 · 0.505808 | 0.517021 | 0.993531 – 1.52257 | 1.21482 |
| A | 162 | 0.501302 · 0.489075 | 0.495188 | 0.849621 – 1.13199 | 0.970778 |
| **AB** ✓ | 450 | 0.40354 · 0.387647 | 0.395594 | 0.753152 – 1.01602 | 0.866624 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.148047 on validation and +0.316638 on test. It won 24 of 24 pairs. The 95% paired interval is [+0.285239, +0.348037]. The required gains were 0.0054364 and 0.0118326, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.0729757 | [+0.0369952, +0.108956] | synergy | Yes | +0.0995948 |
| First pack | +0.135709 | [+0.118155, +0.153263] | synergy | Yes | +0.104154 |
| Replication | +0.150661 | [+0.131488, +0.169835] | synergy | Yes | +0.117659 |

**Synergy** on both packs. The additive forecast missed.

The practical boundaries are ±0.0118326 on the first pack and ±0.0109047 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 512 examples. The starter averaged 1.09047 and the selection averaged 0.846254. Signed gain was +0.244218 with a 95% paired interval of [+0.215726, +0.27271]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.sets.cloud-origin .grove/cloud-origin-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L115) · [Held-out scores](../../../results/research-refits.jsonl#L115) · [Replication](../../../results/research-replication.jsonl#L115) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

# Does centering help a radial feature separate elongated from round clouds?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Set models · `interactions.sets.cloud-origin`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Distinguish round from elongated objects using 24 unordered planar detections. The object center and camera orientation are unavailable. Subtract the cloud centroid and add a learned projection of the point radius. Radius is measured in whichever coordinate frame the encoder receives.

**Data** · Simulated rotated elliptical and isotropic Gaussian clouds of comparable overall size. Input protocol shared with `transfer.sets.geometry`.

**Evaluation** · The camera origin changes and the long axes cover unfamiliar orientations.

**Objective** · Log loss ↓. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Radius from the camera origin confounds position and shape. Centering may make radial spread informative across unfamiliar viewing angles.

Factor A switches on `center`. Factor B switches on `radius`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 512 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 162 | 0.483085 · 0.452404 | 0.467744 | 1.35215 · 1.3103 · 1.37714 | 1.34653 |
| B | 226 | 0.529798 · 0.5281 | 0.528949 | 1.14518 · 0.89906 · 1.06604 | 1.03676 |
| **A** ✓ | 162 | 0.395998 · 0.390901 | 0.393449 | 1.20918 · 1.16777 · 1.3359 | 1.23761 |
| AB | 226 | 0.427922 · 0.4498 | 0.438861 | 0.953131 · 0.860379 · 0.934554 | 0.916021 |

**Confirmed** · The locked model's signed gain over the starter was +0.0742948 on validation and +0.108917 on test. It won 3 of 3 pairs. The 95% paired interval is [-0.0366727, +0.254506]. The required gains were 0.00467744 and 0.0134653, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.0157928 | [+0.00304489, +0.0285407] | synergy | No | -0.0454117 |
| Test | +0.0118219 | [-0.242235, +0.265879] | additive | No | +0.120739 |

The additive forecast matched the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 512 examples. The starter averaged 1.41602 and the selection averaged 1.26398. Signed gain was +0.152036 with a 95% paired interval of [-0.000459289, +0.304531]. **Confirmed**.

The replication contrast was -0.0436777 (antagonism). The interval does not resolve this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.sets.cloud-origin .grove/cloud-origin-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L115) · [Held-out scores](../../../results/research-refits.jsonl#L115) · [Replication](../../../results/research-replication.jsonl#L115) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

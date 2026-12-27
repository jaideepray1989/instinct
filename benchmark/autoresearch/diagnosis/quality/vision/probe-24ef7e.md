# Estimate a registration adjustment from a fiducial

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Computer vision · `diagnosis.vision.probe-24ef7e`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input is one signed 8 by 16 image with eight 4 by 4 sensor windows. Predict a calibrated scalar response. Each example has a shuffled twin with a different target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic vision information-loss experiment with paired interventions and a fixed-size neural readout.

**Evaluation** · Independent draws of shuffled pairs under the same intervention, with fresh nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The patch average cancels a diagonal against its background. Both fiducials integrate to zero. Retain the diagonal as a separate spatial bin. Compare the `diagonal` adapter with the same head and optimizer. The other adapters preserve the colliding representations.

The operator supplied the known diagnosis **C** and locked the `diagonal` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch g · Magnitude features make a negative image indistinguishable from its positive. |
| B | Branch c · The edge filter is insensitive to a constant luminance shift. |
| C | Branch e · The patch average cancels a diagonal against its background. |
| D | Branch f · Max pooling saturates on isolated bright regions. |
| E | Branch a · Spatial averaging loses left versus right polarity. |
| F | Branch b · Strided subsampling misses one lattice phase. |
| G | Branch d · The central crop drops the exterior marker. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.202 · 1.03248 · 1.05112
- Seed 331 · 0.991659 · 1.12884 · 0.950291

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L45) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.0023 | 256/256 |
| `contrast` | 1.00275 | 256/256 |
| `lateral` | 1.00348 | 256/256 |
| `diagonal` | 0.0594737 | 0/256 |
| `brightness` | 1.00291 | 256/256 |
| `border` | 1.00248 | 256/256 |
| `texture` | 1.00236 | 256/256 |
| `alias` | 1.00262 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.00249 · 1.0021 | 1.0023 | 1.02699 · 1.02192 · 1.02167 | 1.02353 |
| **Repair** ✓ | 481 | 0.071667 · 0.0472804 | 0.0594737 | 0.0458547 · 0.0755372 · 0.0344371 | 0.051943 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.942825 on validation and +0.971585 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.916847, +1.02632]. The required gains were 0.010023 and 0.0102353, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.00556 and the selection averaged 0.0645094. Signed gain was +0.941046 with a 95% paired interval of [+0.88757, +0.994521]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.vision.probe-24ef7e .grove/probe-24ef7e-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L45) · [Held-out scores](../../../results/research-refits.jsonl#L45) · [Replication](../../../results/research-replication.jsonl#L45) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

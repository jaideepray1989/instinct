# Estimate material coverage from an inspection window

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Computer vision · `diagnosis.vision.probe-0bc072`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input is one signed 8 by 16 image with eight 4 by 4 sensor windows. Predict a calibrated scalar response. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic vision information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Max pooling saturates on isolated bright regions. The brightest pixel is unchanged. Pool coverage across the whole patch. Compare the `texture` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **D** and locked the `texture` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch g · Magnitude features make a negative image indistinguishable from its positive. |
| B | Branch a · Spatial averaging loses left versus right polarity. |
| C | Branch c · The edge filter is insensitive to a constant luminance shift. |
| D | Branch f · Max pooling saturates on isolated bright regions. |
| E | Branch d · The central crop drops the exterior marker. |
| F | Branch e · The patch average cancels a diagonal against its background. |
| G | Branch b · Strided subsampling misses one lattice phase. |

Starter training loss at the first, middle and last updates

- Seed 209 · 2.01125 · 1.38563 · 1.43367
- Seed 331 · 1.5007 · 1.37148 · 1.38948

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L44) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.18455 | 256/256 |
| `border` | 1.18331 | 256/256 |
| `diagonal` | 1.18318 | 256/256 |
| `contrast` | 1.18423 | 256/256 |
| `texture` | 1.05704 | 0/256 |
| `brightness` | 1.18988 | 256/256 |
| `lateral` | 1.18476 | 256/256 |
| `alias` | 1.18559 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.18521 · 1.1839 | 1.18455 | 1.18714 · 1.17891 · 1.19264 | 1.18623 |
| **Repair** ✓ | 481 | 1.07783 · 1.03624 | 1.05704 | 1.0086 · 1.02499 · 1.07534 | 1.03631 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.12752 on validation and +0.149921 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.0733645, +0.226478]. The required gains were 0.0118455 and 0.0118623, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.18322 and the selection averaged 1.04995. Signed gain was +0.133272 with a 95% paired interval of [+0.0621969, +0.204346]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.vision.probe-0bc072 .grove/probe-0bc072-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L44) · [Held-out scores](../../../results/research-refits.jsonl#L44) · [Replication](../../../results/research-replication.jsonl#L44) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

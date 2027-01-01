# Estimate a camera alignment correction

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Computer vision · `diagnosis.vision.probe-690a34`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input is one signed 8 by 16 image with eight 4 by 4 sensor windows. Predict a calibrated scalar response. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic vision information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Spatial averaging loses left versus right polarity. A horizontal reflection preserves the total response. Preserve one lateral region separately. Compare the `lateral` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **A** and locked the `lateral` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch a · Spatial averaging loses left versus right polarity. |
| B | Branch e · The patch average cancels a diagonal against its background. |
| C | Branch g · Magnitude features make a negative image indistinguishable from its positive. |
| D | Branch f · Max pooling saturates on isolated bright regions. |
| E | Branch b · Strided subsampling misses one lattice phase. |
| F | Branch d · The central crop drops the exterior marker. |
| G | Branch c · The edge filter is insensitive to a constant luminance shift. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.4293 · 1.29387 · 1.40027
- Seed 331 · 1.20823 · 1.32835 · 1.48498

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L47) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.18968 | 256/256 |
| `lateral` | 0.483522 | 0/256 |
| `alias` | 1.19107 | 256/256 |
| `texture` | 1.1892 | 256/256 |
| `diagonal` | 1.18812 | 256/256 |
| `border` | 1.19464 | 256/256 |
| `contrast` | 1.1874 | 256/256 |
| `brightness` | 1.19299 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.18999 · 1.18937 | 1.18968 | 1.17471 · 1.18239 · 1.17246 | 1.17652 |
| **Repair** ✓ | 481 | 0.483686 · 0.483357 | 0.483522 | 0.487585 · 0.486426 · 0.486922 | 0.486977 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.706156 on validation and +0.689542 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.675594, +0.70349]. The required gains were 0.0118968 and 0.0117652, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.17937 and the selection averaged 0.487872. Signed gain was +0.691495 with a 95% paired interval of [+0.667999, +0.714992]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.vision.probe-690a34 .grove/probe-690a34-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L47) · [Held-out scores](../../../results/research-refits.jsonl#L47) · [Replication](../../../results/research-replication.jsonl#L47) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

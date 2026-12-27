# Estimate an optical exposure compensation

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Computer vision · `diagnosis.vision.probe-74ce75`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input is one signed 8 by 16 image with eight 4 by 4 sensor windows. Predict a calibrated scalar response. Each example has a shuffled twin with a different target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic vision information-loss experiment with paired interventions and a fixed-size neural readout.

**Evaluation** · Independent draws of shuffled pairs under the same intervention, with fresh nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The edge filter is insensitive to a constant luminance shift. Spatial differences cancel an additive field. Bypass the derivative with a DC channel. Compare the `brightness` adapter with the same head and optimizer. The other adapters preserve the colliding representations.

The operator supplied the known diagnosis **F** and locked the `brightness` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch e · The patch average cancels a diagonal against its background. |
| B | Branch g · Magnitude features make a negative image indistinguishable from its positive. |
| C | Branch f · Max pooling saturates on isolated bright regions. |
| D | Branch d · The central crop drops the exterior marker. |
| E | Branch a · Spatial averaging loses left versus right polarity. |
| F | Branch c · The edge filter is insensitive to a constant luminance shift. |
| G | Branch b · Strided subsampling misses one lattice phase. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.17574 · 1.0103 · 1.06943
- Seed 331 · 1.04275 · 0.893898 · 1.06421

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L48) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.04809 | 256/256 |
| `border` | 1.04869 | 256/256 |
| `alias` | 1.04843 | 256/256 |
| `diagonal` | 1.0496 | 256/256 |
| `texture` | 1.0487 | 256/256 |
| `brightness` | 0.0360811 | 0/256 |
| `lateral` | 1.04932 | 256/256 |
| `contrast` | 1.04715 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.05373 · 1.04244 | 1.04809 | 1.01665 · 1.01307 · 1.0126 | 1.0141 |
| **Repair** ✓ | 481 | 0.0409105 · 0.0312517 | 0.0360811 | 0.0312093 · 0.0429623 · 0.0473645 | 0.040512 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +1.012 on validation and +0.973591 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.947401, +0.999781]. The required gains were 0.0104809 and 0.010141, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.00901 and the selection averaged 0.0371267. Signed gain was +0.971882 with a 95% paired interval of [+0.944588, +0.999175]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.vision.probe-74ce75 .grove/probe-74ce75-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L48) · [Held-out scores](../../../results/research-refits.jsonl#L48) · [Replication](../../../results/research-replication.jsonl#L48) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

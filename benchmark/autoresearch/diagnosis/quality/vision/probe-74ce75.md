# Estimate an optical exposure compensation

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Computer vision · `diagnosis.vision.probe-74ce75`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input is one signed 8 by 16 image with eight 4 by 4 sensor windows. Predict a calibrated scalar response. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic vision information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The edge filter is insensitive to a constant luminance shift. Spatial differences cancel an additive field. Bypass the derivative with a DC channel. Compare the `brightness` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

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

- Seed 209 · 1.53848 · 1.43588 · 1.42118
- Seed 331 · 1.46732 · 1.35044 · 1.43746

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L48) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.18291 | 256/256 |
| `border` | 1.18238 | 256/256 |
| `alias` | 1.18389 | 256/256 |
| `diagonal` | 1.1861 | 256/256 |
| `texture` | 1.1838 | 256/256 |
| `brightness` | 0.497736 | 0/256 |
| `lateral` | 1.18435 | 256/256 |
| `contrast` | 1.18348 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.17925 · 1.18657 | 1.18291 | 1.17461 · 1.19265 · 1.17646 | 1.18124 |
| **Repair** ✓ | 481 | 0.509084 · 0.486389 | 0.497736 | 0.497585 · 0.518944 · 0.502183 | 0.506237 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.685175 on validation and +0.675 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.670596, +0.679404]. The required gains were 0.0118291 and 0.0118124, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.18257 and the selection averaged 0.501355. Signed gain was +0.68121 with a 95% paired interval of [+0.661867, +0.700554]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.vision.probe-74ce75 .grove/probe-74ce75-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L48) · [Held-out scores](../../../results/research-refits.jsonl#L48) · [Replication](../../../results/research-replication.jsonl#L48) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

# Infer the required photographic correction

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Computer vision · `diagnosis.vision.probe-cf695c`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input is one signed 8 by 16 image with eight 4 by 4 sensor windows. Predict a calibrated scalar response. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic vision information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Magnitude features make a negative image indistinguishable from its positive. Opposite signed contrasts have identical magnitudes. Expose the signed response. Compare the `contrast` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **E** and locked the `contrast` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch a · Spatial averaging loses left versus right polarity. |
| B | Branch d · The central crop drops the exterior marker. |
| C | Branch f · Max pooling saturates on isolated bright regions. |
| D | Branch c · The edge filter is insensitive to a constant luminance shift. |
| E | Branch g · Magnitude features make a negative image indistinguishable from its positive. |
| F | Branch e · The patch average cancels a diagonal against its background. |
| G | Branch b · Strided subsampling misses one lattice phase. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.81815 · 1.35436 · 1.4224
- Seed 331 · 1.5379 · 1.28268 · 1.31567

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L50) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.18328 | 256/256 |
| `border` | 1.18245 | 256/256 |
| `texture` | 1.18331 | 256/256 |
| `brightness` | 1.18353 | 256/256 |
| `lateral` | 1.18535 | 256/256 |
| `alias` | 1.18407 | 256/256 |
| `contrast` | 0.562155 | 0/256 |
| `diagonal` | 1.18333 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.18409 · 1.18248 | 1.18328 | 1.18362 · 1.19632 · 1.18279 | 1.18758 |
| **Repair** ✓ | 481 | 0.559796 · 0.564515 | 0.562155 | 0.562685 · 0.565795 · 0.578117 | 0.568866 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.621129 on validation and +0.618713 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.586242, +0.651184]. The required gains were 0.0118328 and 0.0118758, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.19332 and the selection averaged 0.569611. Signed gain was +0.623708 with a 95% paired interval of [+0.607647, +0.639769]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.vision.probe-cf695c .grove/probe-cf695c-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L50) · [Held-out scores](../../../results/research-refits.jsonl#L50) · [Replication](../../../results/research-replication.jsonl#L50) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

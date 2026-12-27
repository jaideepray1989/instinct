# Estimate exposure after pooling positions

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Set models · `diagnosis.sets.probe-b7b4b2`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each observation is an unordered bag of eight rows with eight fields. Preserve permutation invariance. Predict a calibrated scalar response. Each example has a shuffled twin with a different target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic sets information-loss experiment with paired interventions and a fixed-size neural readout.

**Evaluation** · Independent draws of shuffled pairs under the same intervention, with fresh nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Absolute pooling loses the side of a trade. Reversing every position preserves absolute exposure. Aggregate signed positions. Compare the `polarity` adapter with the same head and optimizer. The other adapters preserve the colliding representations.

The operator supplied the known diagnosis **B** and locked the `polarity` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch d · Separate reductions lose which demand belongs to which resource. |
| B | Branch e · Absolute pooling loses the side of a trade. |
| C | Branch f · A few large responses cancel a majority of small votes. |
| D | Branch a · The strongest vote hides variation in the rest of the panel. |
| E | Branch c · Mean aggregation removes within-fleet spread. |
| F | Branch g · The occupancy count ignores the size of each allocation. |
| G | Branch b · The high bid readout ignores a low outlier. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.02966 · 1.04227 · 1.08615
- Seed 331 · 1.04336 · 1.06136 · 0.967027

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L19) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.02089 | 256/256 |
| `polarity` | 0.0456408 | 0/256 |
| `capacity` | 1.02145 | 256/256 |
| `dispersion` | 1.02506 | 256/256 |
| `quantile` | 1.02216 | 256/256 |
| `binding` | 1.02178 | 256/256 |
| `floor` | 1.02131 | 256/256 |
| `mass` | 1.02298 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.02104 · 1.02074 | 1.02089 | 1.02889 · 1.02857 · 1.03366 | 1.03038 |
| **Repair** ✓ | 481 | 0.0480986 · 0.043183 | 0.0456408 | 0.040497 · 0.0389466 · 0.0489573 | 0.0428003 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.975245 on validation and +0.987577 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.981214, +0.993939]. The required gains were 0.0102089 and 0.0103038, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.02595 and the selection averaged 0.0412671. Signed gain was +0.984682 with a 95% paired interval of [+0.965347, +1.00402]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.sets.probe-b7b4b2 .grove/probe-b7b4b2-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L19) · [Held-out scores](../../../results/research-refits.jsonl#L19) · [Replication](../../../results/research-replication.jsonl#L19) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

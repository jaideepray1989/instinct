# Estimate the adjustment to a pooled capacity request

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Set models · `diagnosis.sets.probe-d507f6`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each observation is an unordered bag of eight rows with eight fields. Preserve permutation invariance. Predict a calibrated scalar response. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic sets information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 160 AdamW steps at learning rate 0.02, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The occupancy count ignores the size of each allocation. All slots are active in both conditions. Retain the largest offered capacity. Compare the `capacity` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **C** and locked the `capacity` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch b · The high bid readout ignores a low outlier. |
| B | Branch e · Absolute pooling loses the side of a trade. |
| C | Branch g · The occupancy count ignores the size of each allocation. |
| D | Branch a · The strongest vote hides variation in the rest of the panel. |
| E | Branch c · Mean aggregation removes within-fleet spread. |
| F | Branch f · A few large responses cancel a majority of small votes. |
| G | Branch d · Separate reductions lose which demand belongs to which resource. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.77473 · 1.61154 · 1.62744
- Seed 331 · 2.06364 · 1.54812 · 1.70001

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L21) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.25683 | 256/256 |
| `dispersion` | 1.25721 | 256/256 |
| `quantile` | 1.25887 | 256/256 |
| `floor` | 1.25682 | 256/256 |
| `binding` | 1.25859 | 256/256 |
| `polarity` | 1.2598 | 256/256 |
| `mass` | 1.25609 | 256/256 |
| `capacity` | 0.489192 | 0/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.25573 · 1.25793 | 1.25683 | 1.26197 · 1.261 · 1.2596 | 1.26086 |
| **Repair** ✓ | 481 | 0.497824 · 0.480559 | 0.489192 | 0.526263 · 0.766523 · 0.489308 | 0.594031 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.767638 on validation and +0.666825 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.293576, +1.04007]. The required gains were 0.0125683 and 0.0126086, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.2525 and the selection averaged 0.500135. Signed gain was +0.752364 with a 95% paired interval of [+0.705583, +0.799145]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.sets.probe-d507f6 .grove/probe-d507f6-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L21) · [Held-out scores](../../../results/research-refits.jsonl#L21) · [Replication](../../../results/research-replication.jsonl#L21) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

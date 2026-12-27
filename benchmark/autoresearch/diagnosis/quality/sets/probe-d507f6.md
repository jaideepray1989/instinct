# Estimate the adjustment to a pooled capacity request

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Set models · `diagnosis.sets.probe-d507f6`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each observation is an unordered bag of eight rows with eight fields. Preserve permutation invariance. Predict a calibrated scalar response. Each example has a shuffled twin with a different target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic sets information-loss experiment with paired interventions and a fixed-size neural readout.

**Evaluation** · Independent draws of shuffled pairs under the same intervention, with fresh nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The occupancy count ignores the size of each allocation. All slots are active in both conditions. Retain the largest offered capacity. Compare the `capacity` adapter with the same head and optimizer. The other adapters preserve the colliding representations.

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

- Seed 209 · 1.06997 · 1.08052 · 0.984067
- Seed 331 · 1.09181 · 0.959783 · 1.06152

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L21) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.02142 | 256/256 |
| `dispersion` | 1.02503 | 256/256 |
| `quantile` | 1.02258 | 256/256 |
| `floor` | 1.02168 | 256/256 |
| `binding` | 1.02194 | 256/256 |
| `polarity` | 1.02276 | 256/256 |
| `mass` | 1.02216 | 256/256 |
| `capacity` | 0.0408595 | 0/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.02103 · 1.02182 | 1.02142 | 1.01516 · 1.01254 · 1.01233 | 1.01334 |
| **Repair** ✓ | 481 | 0.0389208 · 0.0427983 | 0.0408595 | 0.05211 · 0.0402582 · 0.0453104 | 0.0458929 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.980564 on validation and +0.96745 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.955935, +0.978965]. The required gains were 0.0102142 and 0.0101334, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.01011 and the selection averaged 0.040634. Signed gain was +0.969476 with a 95% paired interval of [+0.965663, +0.973289]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.sets.probe-d507f6 .grove/probe-d507f6-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L21) · [Held-out scores](../../../results/research-refits.jsonl#L21) · [Replication](../../../results/research-replication.jsonl#L21) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

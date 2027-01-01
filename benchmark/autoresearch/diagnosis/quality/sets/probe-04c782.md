# Estimate the clearing adjustment in a small auction

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Set models · `diagnosis.sets.probe-04c782`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each observation is an unordered bag of eight rows with eight fields. Preserve permutation invariance. Predict a calibrated scalar response. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic sets information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 160 AdamW steps at learning rate 0.02, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The high bid readout ignores a low outlier. An isolated underbid leaves the highest offer fixed. Retain the minimum bid. Compare the `floor` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **F** and locked the `floor` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch f · A few large responses cancel a majority of small votes. |
| B | Branch g · The occupancy count ignores the size of each allocation. |
| C | Branch d · Separate reductions lose which demand belongs to which resource. |
| D | Branch c · Mean aggregation removes within-fleet spread. |
| E | Branch e · Absolute pooling loses the side of a trade. |
| F | Branch b · The high bid readout ignores a low outlier. |
| G | Branch a · The strongest vote hides variation in the rest of the panel. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.69083 · 1.58781 · 1.49743
- Seed 331 · 1.88235 · 1.63339 · 1.53061

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L15) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.25596 | 256/256 |
| `binding` | 1.25249 | 256/256 |
| `floor` | 0.463792 | 0/256 |
| `mass` | 1.25403 | 256/256 |
| `capacity` | 1.26333 | 256/256 |
| `dispersion` | 1.26512 | 256/256 |
| `quantile` | 1.25544 | 256/256 |
| `polarity` | 1.25233 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.26373 · 1.24818 | 1.25596 | 1.27157 · 1.27525 · 1.33898 | 1.29527 |
| **Repair** ✓ | 481 | 0.458925 · 0.468659 | 0.463792 | 0.427391 · 0.430897 · 0.437534 | 0.431941 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.792163 on validation and +0.863325 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.781317, +0.945332]. The required gains were 0.0125596 and 0.0129527, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.27652 and the selection averaged 0.51665. Signed gain was +0.759872 with a 95% paired interval of [+0.624707, +0.895038]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.sets.probe-04c782 .grove/probe-04c782-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L15) · [Held-out scores](../../../results/research-refits.jsonl#L15) · [Replication](../../../results/research-replication.jsonl#L15) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

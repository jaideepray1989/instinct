# Estimate the clearing adjustment in a small auction

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Set models · `diagnosis.sets.probe-04c782`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each observation is an unordered bag of eight rows with eight fields. Preserve permutation invariance. Predict a calibrated scalar response. Each example has a shuffled twin with a different target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic sets information-loss experiment with paired interventions and a fixed-size neural readout.

**Evaluation** · Independent draws of shuffled pairs under the same intervention, with fresh nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The high bid readout ignores a low outlier. An isolated underbid leaves the highest offer fixed. Retain the minimum bid. Compare the `floor` adapter with the same head and optimizer. The other adapters preserve the colliding representations.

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

- Seed 209 · 1.0018 · 0.972851 · 1.00985
- Seed 331 · 1.02162 · 1.05922 · 1.05964

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L15) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.01495 | 256/256 |
| `binding` | 1.01426 | 256/256 |
| `floor` | 0.0424604 | 0/256 |
| `mass` | 1.01371 | 256/256 |
| `capacity` | 1.01606 | 256/256 |
| `dispersion` | 1.01422 | 256/256 |
| `quantile` | 1.01502 | 256/256 |
| `polarity` | 1.01431 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.01349 · 1.01641 | 1.01495 | 1.01455 · 1.01555 · 1.02303 | 1.01771 |
| **Repair** ✓ | 481 | 0.0485458 · 0.036375 | 0.0424604 | 0.0434441 · 0.0434362 · 0.0461317 | 0.0443373 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.972489 on validation and +0.973374 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.965681, +0.981067]. The required gains were 0.0101495 and 0.0101771, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.02372 and the selection averaged 0.0422767. Signed gain was +0.981442 with a 95% paired interval of [+0.953935, +1.00895]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.sets.probe-04c782 .grove/probe-04c782-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L15) · [Held-out scores](../../../results/research-refits.jsonl#L15) · [Replication](../../../results/research-replication.jsonl#L15) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

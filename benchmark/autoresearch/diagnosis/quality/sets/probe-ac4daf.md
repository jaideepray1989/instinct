# Estimate a committee's settlement adjustment

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Set models · `diagnosis.sets.probe-ac4daf`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each observation is an unordered bag of eight rows with eight fields. Preserve permutation invariance. Predict a calibrated scalar response. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic sets information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 160 AdamW steps at learning rate 0.02, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

A few large responses cancel a majority of small votes. Opposing groups have the same mean. Estimate a central quantile of the votes. Compare the `quantile` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **E** and locked the `quantile` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch e · Absolute pooling loses the side of a trade. |
| B | Branch c · Mean aggregation removes within-fleet spread. |
| C | Branch g · The occupancy count ignores the size of each allocation. |
| D | Branch b · The high bid readout ignores a low outlier. |
| E | Branch f · A few large responses cancel a majority of small votes. |
| F | Branch a · The strongest vote hides variation in the rest of the panel. |
| G | Branch d · Separate reductions lose which demand belongs to which resource. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.58631 · 1.53791 · 1.54334
- Seed 331 · 1.53102 · 1.55897 · 1.67967

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L18) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.26576 | 256/256 |
| `capacity` | 1.26515 | 256/256 |
| `polarity` | 1.2695 | 256/256 |
| `dispersion` | 1.27656 | 256/256 |
| `binding` | 1.27025 | 256/256 |
| `quantile` | 0.455969 | 0/256 |
| `floor` | 1.26822 | 256/256 |
| `mass` | 1.26285 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.27198 · 1.25955 | 1.26576 | 1.26318 · 1.25981 · 1.25847 | 1.26049 |
| **Repair** ✓ | 481 | 0.459773 · 0.452166 | 0.455969 | 0.516668 · 0.471291 · 0.507792 | 0.498584 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.809793 on validation and +0.761903 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.704408, +0.819398]. The required gains were 0.0126576 and 0.0126049, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.27145 and the selection averaged 0.473541. Signed gain was +0.79791 with a 95% paired interval of [+0.700877, +0.894944]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.sets.probe-ac4daf .grove/probe-ac4daf-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L18) · [Held-out scores](../../../results/research-refits.jsonl#L18) · [Replication](../../../results/research-replication.jsonl#L18) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

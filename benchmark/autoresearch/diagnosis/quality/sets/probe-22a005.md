# Estimate the balancing cost of a dispatch group

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Set models · `diagnosis.sets.probe-22a005`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each observation is an unordered bag of eight rows with eight fields. Preserve permutation invariance. Predict a calibrated scalar response. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic sets information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 160 AdamW steps at learning rate 0.02, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Separate reductions lose which demand belongs to which resource. Assignments with the same demand totals have opposite coupling. Aggregate the product within each row. Compare the `binding` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **D** and locked the `binding` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch g · The occupancy count ignores the size of each allocation. |
| B | Branch c · Mean aggregation removes within-fleet spread. |
| C | Branch e · Absolute pooling loses the side of a trade. |
| D | Branch d · Separate reductions lose which demand belongs to which resource. |
| E | Branch b · The high bid readout ignores a low outlier. |
| F | Branch a · The strongest vote hides variation in the rest of the panel. |
| G | Branch f · A few large responses cancel a majority of small votes. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.81047 · 1.72068 · 1.65723
- Seed 331 · 1.81642 · 1.61772 · 1.5258

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L16) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.26588 | 256/256 |
| `floor` | 1.26508 | 256/256 |
| `quantile` | 1.26789 | 256/256 |
| `binding` | 0.505617 | 0/256 |
| `polarity` | 1.26496 | 256/256 |
| `capacity` | 1.27181 | 256/256 |
| `dispersion` | 1.26303 | 256/256 |
| `mass` | 1.26453 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.26076 · 1.271 | 1.26588 | 1.26982 · 1.26372 · 1.27386 | 1.26913 |
| **Repair** ✓ | 481 | 0.52095 · 0.490283 | 0.505617 | 0.465167 · 0.452945 · 0.451203 | 0.456438 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.76026 on validation and +0.812695 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.789961, +0.835428]. The required gains were 0.0126588 and 0.0126913, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.26782 and the selection averaged 0.456932. Signed gain was +0.810883 with a 95% paired interval of [+0.768691, +0.853075]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.sets.probe-22a005 .grove/probe-22a005-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L16) · [Held-out scores](../../../results/research-refits.jsonl#L16) · [Replication](../../../results/research-replication.jsonl#L16) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

# Estimate exposure after pooling positions

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Set models · `diagnosis.sets.probe-b7b4b2`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each observation is an unordered bag of eight rows with eight fields. Preserve permutation invariance. Predict a calibrated scalar response. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic sets information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 160 AdamW steps at learning rate 0.02, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Absolute pooling loses the side of a trade. Reversing every position preserves absolute exposure. Aggregate signed positions. Compare the `polarity` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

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

- Seed 209 · 1.63978 · 1.54319 · 1.62129
- Seed 331 · 1.72965 · 1.54241 · 1.47328

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L19) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.28888 | 256/256 |
| `polarity` | 0.461619 | 0/256 |
| `capacity` | 1.29186 | 256/256 |
| `dispersion` | 1.28572 | 256/256 |
| `quantile` | 1.28048 | 256/256 |
| `binding` | 1.29432 | 256/256 |
| `floor` | 1.28907 | 256/256 |
| `mass` | 1.27529 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.28875 · 1.28901 | 1.28888 | 1.25905 · 1.27721 · 1.26959 | 1.26862 |
| **Repair** ✓ | 481 | 0.488492 · 0.434746 | 0.461619 | 0.442008 · 0.46108 · 0.456292 | 0.453127 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.827264 on validation and +0.815492 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.810636, +0.820347]. The required gains were 0.0128888 and 0.0126862, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.26742 and the selection averaged 0.471046. Signed gain was +0.796379 with a 95% paired interval of [+0.754888, +0.837869]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.sets.probe-b7b4b2 .grove/probe-b7b4b2-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L19) · [Held-out scores](../../../results/research-refits.jsonl#L19) · [Replication](../../../results/research-replication.jsonl#L19) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

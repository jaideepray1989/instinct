# Estimate a committee's settlement adjustment

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Set models · `diagnosis.sets.probe-ac4daf`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each observation is an unordered bag of eight rows with eight fields. Preserve permutation invariance. Predict a calibrated scalar response. Each example has a shuffled twin with a different target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic sets information-loss experiment with paired interventions and a fixed-size neural readout.

**Evaluation** · Independent draws of shuffled pairs under the same intervention, with fresh nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

A few large responses cancel a majority of small votes. Opposing groups have the same mean. Estimate a central quantile of the votes. Compare the `quantile` adapter with the same head and optimizer. The other adapters preserve the colliding representations.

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

- Seed 209 · 0.981951 · 0.966071 · 1.0642
- Seed 331 · 1.12638 · 1.10693 · 1.13304

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L18) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.01609 | 256/256 |
| `capacity` | 1.018 | 256/256 |
| `polarity` | 1.01618 | 256/256 |
| `dispersion` | 1.01502 | 256/256 |
| `binding` | 1.01642 | 256/256 |
| `quantile` | 0.0532768 | 0/256 |
| `floor` | 1.01663 | 256/256 |
| `mass` | 1.01634 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.01106 · 1.02112 | 1.01609 | 1.01996 · 1.02224 · 1.01942 | 1.02054 |
| **Repair** ✓ | 481 | 0.060468 · 0.0460856 | 0.0532768 | 0.0331754 · 0.0509099 · 0.0403956 | 0.0414937 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.962813 on validation and +0.979044 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.959841, +0.998248]. The required gains were 0.0101609 and 0.0102054, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.03199 and the selection averaged 0.0406333. Signed gain was +0.991352 with a 95% paired interval of [+0.985845, +0.996859]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.sets.probe-ac4daf .grove/probe-ac4daf-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L18) · [Held-out scores](../../../results/research-refits.jsonl#L18) · [Replication](../../../results/research-replication.jsonl#L18) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

# Estimate a correction from a distributed sensor fleet

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Set models · `diagnosis.sets.probe-c69a53`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each observation is an unordered bag of eight rows with eight fields. Preserve permutation invariance. Predict a calibrated scalar response. Each example has a shuffled twin with a different target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic sets information-loss experiment with paired interventions and a fixed-size neural readout.

**Evaluation** · Independent draws of shuffled pairs under the same intervention, with fresh nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Mean aggregation removes within-fleet spread. Opposing deviations cancel exactly. Pool squared observations before reduction. Compare the `dispersion` adapter with the same head and optimizer. The other adapters preserve the colliding representations.

The operator supplied the known diagnosis **A** and locked the `dispersion` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch c · Mean aggregation removes within-fleet spread. |
| B | Branch e · Absolute pooling loses the side of a trade. |
| C | Branch d · Separate reductions lose which demand belongs to which resource. |
| D | Branch b · The high bid readout ignores a low outlier. |
| E | Branch f · A few large responses cancel a majority of small votes. |
| F | Branch a · The strongest vote hides variation in the rest of the panel. |
| G | Branch g · The occupancy count ignores the size of each allocation. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.05232 · 1.12904 · 1.03543
- Seed 331 · 1.08273 · 1.05952 · 1.00915

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L20) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.02845 | 256/256 |
| `floor` | 1.02829 | 256/256 |
| `binding` | 1.0289 | 256/256 |
| `polarity` | 1.02737 | 256/256 |
| `mass` | 1.0279 | 256/256 |
| `quantile` | 1.02867 | 256/256 |
| `dispersion` | 0.0329462 | 0/256 |
| `capacity` | 1.02754 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.03386 · 1.02305 | 1.02845 | 1.01741 · 1.01518 · 1.01764 | 1.01674 |
| **Repair** ✓ | 481 | 0.0333004 · 0.032592 | 0.0329462 | 0.0343767 · 0.0317722 · 0.0377601 | 0.0346364 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.995506 on validation and +0.982107 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.977284, +0.98693]. The required gains were 0.0102845 and 0.0101674, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.01105 and the selection averaged 0.0326027. Signed gain was +0.978449 with a 95% paired interval of [+0.974559, +0.98234]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.sets.probe-c69a53 .grove/probe-c69a53-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L20) · [Held-out scores](../../../results/research-refits.jsonl#L20) · [Replication](../../../results/research-replication.jsonl#L20) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

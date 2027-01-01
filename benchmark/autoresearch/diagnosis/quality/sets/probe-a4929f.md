# Estimate the net response of a panel array

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Set models · `diagnosis.sets.probe-a4929f`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each observation is an unordered bag of eight rows with eight fields. Preserve permutation invariance. Predict a calibrated scalar response. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic sets information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 160 AdamW steps at learning rate 0.02, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The strongest vote hides variation in the rest of the panel. One fixed positive vote pins the maximum. Average all signed votes. Compare the `mass` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **G** and locked the `mass` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch d · Separate reductions lose which demand belongs to which resource. |
| B | Branch f · A few large responses cancel a majority of small votes. |
| C | Branch c · Mean aggregation removes within-fleet spread. |
| D | Branch b · The high bid readout ignores a low outlier. |
| E | Branch g · The occupancy count ignores the size of each allocation. |
| F | Branch e · Absolute pooling loses the side of a trade. |
| G | Branch a · The strongest vote hides variation in the rest of the panel. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.8484 · 1.56755 · 1.65612
- Seed 331 · 1.74873 · 1.70682 · 1.56794

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L17) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.26535 | 256/256 |
| `quantile` | 1.27188 | 256/256 |
| `binding` | 1.26845 | 256/256 |
| `polarity` | 1.26808 | 256/256 |
| `mass` | 0.504111 | 0/256 |
| `dispersion` | 1.26986 | 256/256 |
| `floor` | 1.26746 | 256/256 |
| `capacity` | 1.26351 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.26365 · 1.26705 | 1.26535 | 1.28628 · 1.2539 · 1.26822 | 1.26947 |
| **Repair** ✓ | 481 | 0.468433 · 0.539789 | 0.504111 | 0.488361 · 0.440516 · 0.450172 | 0.459683 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.761235 on validation and +0.809782 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.7836, +0.835965]. The required gains were 0.0126535 and 0.0126947, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.26296 and the selection averaged 0.435773. Signed gain was +0.827186 with a 95% paired interval of [+0.799403, +0.854969]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.sets.probe-a4929f .grove/probe-a4929f-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L17) · [Held-out scores](../../../results/research-refits.jsonl#L17) · [Replication](../../../results/research-replication.jsonl#L17) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

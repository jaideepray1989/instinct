# Estimate a fee adjustment from a volume report

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Tabular models · `diagnosis.tabular.probe-0cb5da`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Each row has eight pairs of related numerical fields. Predict a calibrated scalar response. Each example has a shuffled twin with a different target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic tabular information-loss experiment with paired interventions and a fixed-size neural readout.

**Evaluation** · Independent draws of shuffled pairs under the same intervention, with fresh nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Share normalization discards total throughput. Scaling both flows preserves their ratio. Include one flow on its original scale. Compare the `scale` adapter with the same head and optimizer. The other adapters preserve the colliding representations.

The operator supplied the known diagnosis **F** and locked the `scale` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch e · A categorical hash conflates distinct sectors. |
| B | Branch b · Integer bucketing destroys within-bin variation. |
| C | Branch c · A tied pair encoder drops the distinction between counterparties. |
| D | Branch a · Top coding merges distinct high-valued accounts. |
| E | Branch f · The log transform discards the sign of the balance. |
| F | Branch g · Share normalization discards total throughput. |
| G | Branch d · A missing primary field suppresses the companion value. |

Starter training loss at the first, middle and last updates

- Seed 209 · 1.0052 · 1.06418 · 1.08596
- Seed 331 · 1.00335 · 1.09787 · 1.0643

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L30) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.00399 | 256/256 |
| `resolution` | 1.00354 | 256/256 |
| `missing` | 1.00643 | 256/256 |
| `range` | 1.00537 | 256/256 |
| `scale` | 0.043174 | 0/256 |
| `balance` | 1.00376 | 256/256 |
| `roles` | 1.00635 | 256/256 |
| `categories` | 1.00301 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.00222 · 1.00576 | 1.00399 | 1.00724 · 1.00816 · 1.00964 | 1.00835 |
| **Repair** ✓ | 481 | 0.0468532 · 0.0394947 | 0.043174 | 0.0431677 · 0.0403925 · 0.0422746 | 0.0419449 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.960818 on validation and +0.966403 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.961369, +0.971437]. The required gains were 0.0100399 and 0.0100835, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.00635 and the selection averaged 0.0431833. Signed gain was +0.963169 with a 95% paired interval of [+0.95602, +0.970318]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.tabular.probe-0cb5da .grove/probe-0cb5da-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L30) · [Held-out scores](../../../results/research-refits.jsonl#L30) · [Replication](../../../results/research-replication.jsonl#L30) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)

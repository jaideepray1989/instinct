# Which network design helps rank music gear when product pairs rarely repeat?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Deep neural network rankers (DNN)](README.md) · OSS experiments · `oss-q002`

## Problem

A musical equipment recommender averages five recent product IDs, applies a 32-wide GELU layer and scores items with an independent readout. Few product pairs repeat in the review histories.

**Objective** · Maximize validation NDCG@10 averaged over three training seeds.

### Constraints

- Keep input features, pooling and the five-item window fixed.
- Use AdamW at 0.003 with the same minibatch and epoch budgets.

## Measured results

With **Item weight tying**, mean NDCG@10 rose from 0.038809 to 0.040332. This intervention ranked first or tied for first in 2 of 3 paired observations.

**Metric** · NDCG@10 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Independent embedding and output matrices, one hidden layer | 0.038808664 | — |
| A | **Item weight tying** · Winner | 0.040331791 | **+0.001523127** |
| B | Residual tower | 0.039577704 | +0.00076904 |

**Limits** · Amazon Musical Instruments. The two architectural changes have opposite effects on parameter count. Seed orderings vary.

## Interventions

### A. Item weight tying

Use the input embedding matrix as the output layer weights.

### B. Residual tower

Add a residual linear, GELU and layer normalization block after the hidden layer.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Tie only the biases or initialize separate weights identically.
- **B** · Deepen the network without a skip connection.

</details>

## Paired observations

Real logged validation, no retraining. modelgrove/assets/memory-grid.jsonl.gz, dataset instruments, (model, recipe or edit) in baseline then label order (('dnn', 0), ('dnn', 8), ('dnn', 16)), seeds (209, 331, 547). Five training epochs. Rank unseen items across the catalog for each user's penultimate timestamp group. Final group reserved for test.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 209 | 0.035773414 | 0.041557043 | 0.039238698 |
| 331 | 0.045007228 | 0.038809083 | 0.04357461 |
| 547 | 0.03564535 | 0.040629248 | 0.035919804 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/ranking.py#L124-L151) · `ranking.py` · `tower` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L2)
- [Case prompt](../../../oss/data/cases.jsonl#L2) · [Answer key](../../../oss/data/answers.jsonl#L2)

---

[← oss-q001](oss-q001.md) · [All cases](../../README.md) · [oss-q006 →](oss-q006.md)

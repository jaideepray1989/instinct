# How can ten recommendations cover more of a shopper’s preferred categories?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Recommender systems](README.md) · OSS experiments · `oss-q022`

## Problem

A ten-slot storefront sorts by noisy relevance scores. Near-duplicates often occupy several slots. A shopper benefits from seeing at least one product from each of five preferred categories.

**Objective** · Maximize the fraction of each shopper's five preferred categories covered in ten slots.

### Constraints

- Use only candidate scores and category IDs. Never display an item twice.
- Fill ten slots greedily without changing the first item.

## Measured results

With **Category exclusion**, mean category recall@10 rose from 0.52914 to 0.99714. This intervention ranked first or tied for first in 5 of 5 paired observations.

**Metric** · category recall@10 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Greedy ranking without a diversity adjustment | 0.529142857 | — |
| A | Cumulative discount | 0.963 | +0.433857143 |
| B | **Category exclusion** · Winner | 0.997142857 | **+0.468** |

**Limits** · This utility rewards distinct categories only. It says nothing about conversion or the value of a second relevant item.

## Interventions

### A. Cumulative discount

Subtract 0.5 from each remaining item's score whenever its category is selected.

### B. Category exclusion

Exclude a category from later slots after its first appearance.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Apply the penalty once only or exclude all repeats.
- **B** · Penalize repeat categories but still permit repeats within the ten slots.

</details>

## Paired observations

Synthetic simulation with paired NumPy seeds (38, 430, 1957, 2004, 6619). 280 shoppers, 360 products, 24 categories. Latent top five categories are relevant. Item scores include Gaussian noise SD 0.4. All alternatives see the same draw. Rank ties use ascending candidate index.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 38 | 0.537857143 | 0.954285714 | 0.996428571 |
| 430 | 0.516428571 | 0.965 | 0.997857143 |
| 1957 | 0.552857143 | 0.962857143 | 0.997142857 |
| 2004 | 0.526428571 | 0.967142857 | 0.995714286 |
| 6619 | 0.512142857 | 0.965714286 | 0.998571429 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/ranking.py#L1155-L1187) · `ranking.py` · `variety` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L22)
- [Case prompt](../../../oss/data/cases.jsonl#L22) · [Answer key](../../../oss/data/answers.jsonl#L22)

---

[← oss-q020](oss-q020.md) · [All cases](../../README.md) · [oss-q024 →](oss-q024.md)

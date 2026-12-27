# Which tabular model setup scores highest within a 0.8-second budget?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Tabular models and forecasting](README.md) · Original archive · `q54-tabular-models-latency`

## Problem

You serve a tabular foundation model and measure it on a public benchmark with 816 dataset splits. It can average several passes that differ only in preprocessing and column order. With a single pass its Elo is 1,874 at 0.15 seconds of normalised fit and predict time. A second foundation model from another lab scores 1,922 in a single pass at 0.36 seconds. Nothing is fine-tuned.

**Objective** · Reach the highest Elo with at most about 0.8 seconds of normalised time.

### Constraints

- No fine-tuning and no per-dataset tuning.

## Measured results

Averaging one pass each of Kumo and LimiX gained 146.7 Elo points over one Kumo pass in 0.581 seconds. Blending four Kumo passes with one LimiX pass gained 189.6 points in 0.673 seconds.

- **Metric** · Elo on the benchmark
- **Comparison** · Head-to-head comparison
- **Effect** · Elo points over a single pass of the first model

| ID | Intervention | Effect |
|---|---|---:|
| A | More passes of the same model | +121.5 |
| B | **Average the two different models** · Winner | **+146.7** |
| C | Switch to the second model | +47.9 |

**Limits** · The source reports a paired interval only for the larger blend against 16 passes (+68 Elo, 95% interval 22 to 119).

## Interventions

### A. More passes of the same model

Average more passes of the first model with varied preprocessing or column order.

16 passes, 0.79 seconds; 8 passes give 118.4.

### B. Average the two different models

Blend the predictions of the two foundation models.

One pass each, 0.58 seconds. With four passes of the first model the blend gains 189.6.

### C. Switch to the second model

Serve a single pass of the second model instead.

<details>
<summary>Evidence excerpts from the archive</summary>

- `Kumo-1 1874.2 0.075 0.148`
- `Kumo-8 1992.6 0.223 0.490`
- `LimiX-2-1016 (first pipeline only) 1922.1 0.344 0.362`
- `Kumo-1 + one LimiX pipeline 2020.9 0.430 0.581`
- `Kumo-4 + one LimiX pipeline 2063.8 0.483 0.673`
- `Kumo-16 (GH200 timing) 1995.7 0.335 0.793`

</details>

## Sources

- [Tabra Blends: Improving the Accuracy-Latency Trade-off with Complementary Tabular Models](https://arxiv.org/abs/2611.32859) · 2026-11-24
  - Table 1
- [Case prompt](../../../archive/original/data/cases.jsonl#L54) · [Answer key](../../../archive/original/data/answers.jsonl#L54)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q51-mlp-tabular-regression](q51-mlp-tabular-regression.md) · [All cases](../../README.md) · [oss-q027 →](oss-q027.md)

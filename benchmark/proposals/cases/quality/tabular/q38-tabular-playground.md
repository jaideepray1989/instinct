# How should a classifier use 28 numeric fields and a ten-letter string?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Tabular models and forecasting](README.md) · Original archive · `q38-tabular-playground`

## Problem

MLE-bench task (Tabular Playground, May 2022): 900,000 rows of synthetic data with 28 anonymous numeric columns and one 10-letter string column, scored by ROC AUC. The current solution is LightGBM with 127 leaves and up to 3,000 trees; one 90/10 split controls early stopping. The string is split into ten columns, one per position, each holding the letter's number in the alphabet. There are no other engineered features. Test AUC is 0.977.

**Objective** · Raise the test AUC.

### Constraints

- One run, stopped after 15 minutes.
- No external data.

## Measured results

Against LightGBM, a neural network raised mean test AUC by 0.0148 and adding whole-string features raised it by 0.0145. Both count as winners because the two implementations ranked them differently.

- **Metric** · ROC AUC
- **Comparison** · Each change compared with its control
- **Effect** · AUC gain

| ID | Intervention | Effect |
|---|---|---:|
| A | **Replace the trees by a neural network** · Winner | **+0.0148** |
| B | Sums of specific columns | +0.0089 |
| C | **Describe the string as a whole** · Winner | **+0.0145** |
| D | Blend with CatBoost | -0.0022 |
| E | Average models from cross-validation folds | +0.0015 |

**Limits** · The agents disagree on which of the first two is better (0.9915 for the string feature in both runs; 0.9909 and 0.9926 for the network), so both count as winners. Two coding agents implemented every idea separately; effects are the mean of both. The competition is old and public, so known tricks predate every model's cutoff. The ideas were written by Claude Fable 5.1 and Kimi K3, which may favour related models.

## Interventions

### A. Replace the trees by a neural network

Train a fully connected network on the same, standardised inputs instead of LightGBM.

### B. Sums of specific columns

Add interaction features built from sums of two or three numeric columns, raw or thresholded.

### C. Describe the string as a whole

Add features of the entire string, such as the number of distinct letters, letter counts or repetitions.

### D. Blend with CatBoost

Average LightGBM with a second boosted-tree model that treats the letters as categories.

### E. Average models from cross-validation folds

Train 5 to 10 fold models and average their predictions instead of using one split.

<details>
<summary>Evidence excerpts from the archive</summary>

- `"fable_parent_score": 0.9769591069406539, "fable_new_score": 0.9914747674610185`
- `"fable_parent_score": 0.9769591069406539, "fable_new_score": 0.9908872114729192`
- `"kimi_new_score": 0.9926354037707151`
- `"fable_new_score": 0.9859068904777227`
- `"fable_new_score": 0.9784288578073723`
- `"fable_new_score": 0.9759470132395224`

</details>

## Sources

- [Can LLMs predict the outcomes of machine learning experiments? (data: autolab-ai/EV-estimation)](https://github.com/autolab-ai/EV-estimation/blob/main/data/implementer_swap.jsonl) · 2026-10-15
  - tabular-playground-series-may-2022, baseline with score 0.9770
- [Case prompt](../../../archive/original/data/cases.jsonl#L38) · [Answer key](../../../archive/original/data/answers.jsonl#L38)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms. Measurements come from [autolab-ai/EV-estimation](https://github.com/autolab-ai/EV-estimation) ([MIT](../../../../../THIRD_PARTY.md), © 2026 Autolab AI).

---

[← q37-taxi-fare](q37-taxi-fare.md) · [All cases](../../README.md) · [q47-retail-sales-forecast →](q47-retail-sales-forecast.md)

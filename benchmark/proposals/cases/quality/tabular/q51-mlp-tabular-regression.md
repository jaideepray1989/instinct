# Which training change reduces regression error across 41 tabular datasets?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Tabular models and forecasting](README.md) · Original archive · `q51-mlp-tabular-regression`

## Problem

You maintain a plain MLP for tabular regression and evaluate it on 41 public datasets, tuning hyperparameters separately on each. It is trained on standardised targets with mean squared error, AdamW and early stopping. You want one change to the recipe that lowers RMSE across the collection. Several papers propose replacing squared error by other objectives.

**Objective** · Lower RMSE on as many of the datasets as possible.

### Constraints

- The architecture stays a plain MLP.
- No ensembling.

## Measured results

Replacing AdamW with Muon while keeping squared error reduced RMSE by a median 1.5% across 41 datasets. It won on 18, tied on 19 and lost on four.

- **Metric** · median relative RMSE improvement over 41 datasets
- **Comparison** · Head-to-head comparison
- **Effect** · % over mean squared error with AdamW

| ID | Intervention | Effect |
|---|---|---:|
| A | Quantile loss | +0.67 |
| B | **Change the optimizer** · Winner | **+1.5** |
| C | Predict a histogram over the target | +0.78 |

**Limits** · Combined with the new optimizer the two objectives reach +2.34 and +2.18. Wins, ties and losses against the baseline are 18/19/4 for the optimizer and 19/19/3 and 15/23/3 for the objectives.

## Interventions

### A. Quantile loss

Predict one or many quantiles with the pinball loss instead of the mean.

### B. Change the optimizer

Replace AdamW by Muon or a similar orthogonalised optimizer for the weight matrices.

### C. Predict a histogram over the target

Turn regression into classification over bins with softened targets (HL-Gauss and similar).

<details>
<summary>Evidence excerpts from the archive</summary>

- `MSE — — +1.50 18 / 19 / 4`
- `HL-Gaussian +0.78 19 / 19 / 3 +2.34 26 / 11 / 4`
- `quantile loss +0.67 15 / 23 / 3 +2.18 24 / 13 / 4`

</details>

## Sources

- [Revisiting Tabular Deep Regression: Objectives and the Limits of Global Early Stopping](https://arxiv.org/abs/2610.13909) · 2026-10-09
  - Table 1
- [Case prompt](../../../archive/original/data/cases.jsonl#L51) · [Answer key](../../../archive/original/data/answers.jsonl#L51)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q47-retail-sales-forecast](q47-retail-sales-forecast.md) · [All cases](../../README.md) · [q54-tabular-models-latency →](q54-tabular-models-latency.md)

# What makes total sales forecasts more accurate over a replenishment window?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Tabular models and forecasting](README.md) · Original archive · `q47-retail-sales-forecast`

## Problem

A retailer forecasts daily sales per product for each distribution centre; replenishment uses the total over a planning window. A pretrained time-series transformer reads the centre's own sales history and predicts each day. In online tests it beats the old deep-learning model by about 16% in accuracy over the planning window. Structured business conditions are known in advance for each product and date, sales of the other centres and national totals are available, and planners write free-text notes about events. The model is trained on the error of single days.

**Objective** · Improve accuracy over the planning window.

### Constraints

- One model for all products and centres.
- Only information known when the forecast is made.

## Measured results

Removing known business conditions from the full forecast cut its planning-window accuracy advantage over the old model from 18.99% to 16.03%, a loss of 2.96 percentage points.

- **Metric** · accuracy improvement over the old model, planning window (%)
- **Comparison** · Leave-one-out ablation
- **Effect** · points lost when the component is removed from the full model

| ID | Intervention | Effect |
|---|---|---:|
| A | Use other centres and national sales | +2.03 |
| B | Read the planners' notes | +1.34 |
| C | **Feed the known business conditions** · Winner | **+2.96** |
| D | Train on the total over the window | +2.49 |

**Limits** · No uncertainty is reported and the four effects are close. The order is the same for daily accuracy (2.10, 1.73, 1.56, 1.42).

## Interventions

### A. Use other centres and national sales

Let the model read or exchange information with sales series of other regions.

### B. Read the planners' notes

Condition the forecast on free text or other unstructured descriptions.

### C. Feed the known business conditions

Give the model structured covariates that are known in advance for the product and date.

### D. Train on the total over the window

Add a loss on cumulative or window-level sales next to the daily loss.

<details>
<summary>Evidence excerpts from the archive</summary>

- `TimeHF 2.0 19.44 18.99`
- `w/o covariate information 17.34 16.03`
- `w/o cumulative supervision 17.71 16.50`
- `w/o regional information 17.88 16.96`
- `w/o multimodal information 18.02 17.65`

</details>

## Sources

- [TimeHF 2.0: Multimodal, Multivariate, and Multi-Region Collaborative Forecasting for Large-Scale Retail Supply Chains](https://arxiv.org/abs/2611.10521) · 2026-11-07
  - Table 2
- [Case prompt](../../../archive/original/data/cases.jsonl#L47) · [Answer key](../../../archive/original/data/answers.jsonl#L47)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q38-tabular-playground](q38-tabular-playground.md) · [All cases](../../README.md) · [q51-mlp-tabular-regression →](q51-mlp-tabular-regression.md)

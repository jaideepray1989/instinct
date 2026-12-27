# What reduces New York taxi fare errors within a 15-minute training budget?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Tabular models and forecasting](README.md) · Original archive · `q37-taxi-fare`

## Problem

MLE-bench task: predict New York taxi fares from pickup and dropoff coordinates, time and passenger count, scored by RMSE in dollars. The current solution is one LightGBM model trained on the first 1 million of about 55 million labelled rows. Its features are the raw coordinates, straight-line distance, passenger count, calendar fields and the distance of both ends to the three airports. Training rows with impossible coordinates are dropped, and such test rows simply get the mean fare. RMSE is 4.10.

**Objective** · Lower the test RMSE.

### Constraints

- One run, stopped after 15 minutes.
- No external data.

## Measured results

Using at least ten times as many training rows cut taxi fare RMSE by 0.1047 dollars on average compared with the one-million-row LightGBM model. Both versions used airport distances.

- **Metric** · RMSE (dollars)
- **Comparison** · Each change compared with its control
- **Effect** · RMSE reduction in dollars

| ID | Intervention | Effect |
|---|---|---:|
| A | Trip direction and street-grid features | +0.0169 |
| B | **Train on far more rows** · Winner | **+0.1047** |
| C | Model the odd rows instead of discarding them | +0.0109 |

**Limits** · Starting point is the baseline after airport distances were added; on the plain baseline the two agents disagree about which idea is best. Two coding agents implemented every idea separately; effects are the mean of both. The competition is old and public, so known tricks predate every model's cutoff. The ideas were written by Claude Fable 5.1 and Kimi K3, which may favour related models.

## Interventions

### A. Trip direction and street-grid features

Add features of the pickup-to-dropoff vector: coordinate differences, bearing, or Manhattan distance along the rotated street grid.

### B. Train on far more rows

Use ten times or more of the available labelled rows instead of 1 million.

### C. Model the odd rows instead of discarding them

Keep rows with invalid coordinates or passenger counts in training, flag them, and predict such test rows with the model.

<details>
<summary>Evidence excerpts from the archive</summary>

- `"fable_parent_score": 4.101640504036945, "fable_new_score": 3.9969008344402024`
- `"fable_parent_score": 4.101640504036945, "fable_new_score": 4.084776707609967`
- `"fable_parent_score": 4.101640504036945, "fable_new_score": 4.086433447043803`
- `"kimi_new_score": 4.095013011761264`

</details>

## Sources

- [Can LLMs predict the outcomes of machine learning experiments? (data: autolab-ai/EV-estimation)](https://github.com/autolab-ai/EV-estimation/blob/main/data/implementer_swap.jsonl) · 2026-10-15
  - new-york-city-taxi-fare-prediction, solution with score 4.1016
- [Case prompt](../../../archive/original/data/cases.jsonl#L37) · [Answer key](../../../archive/original/data/answers.jsonl#L37)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms. Measurements come from [autolab-ai/EV-estimation](https://github.com/autolab-ai/EV-estimation) ([MIT](../../../../../THIRD_PARTY.md), © 2026 Autolab AI).

---

[← q07-tabular-foundation-regression](q07-tabular-foundation-regression.md) · [All cases](../../README.md) · [q38-tabular-playground →](q38-tabular-playground.md)

# Wave 2

Trial 1 remained the validation winner for all three Instruments models. Every Music model improved. The table gives absolute NDCG@10 changes relative to trial 1, rounded to five decimal places.

| Task | Trial 4 | Trial 5 | Trial 6 | Winner |
| --- | ---: | ---: | ---: | ---: |
| Instruments GR | -0.00031 | -0.00042 | -0.00611 | 1 |
| Instruments SLM | -0.00416 | -0.00254 | -0.00692 | 1 |
| Instruments DNN | -0.00255 | -0.00094 | -0.00517 | 1 |
| Music GR | +0.00258 | +0.00246 | -0.00313 | 4 |
| Music SLM | +0.00118 | +0.00338 | -0.00306 | 5 |
| Music DNN | +0.00240 | +0.00352 | -0.00268 | 5 |

Trial 4 reduced only the popularity coefficient. This helped Music and hurt Instruments across families. Trial 5 favored links that point forward and included changes to content and neural weights. It won on Music SLM and DNN, but these results cannot isolate the effect of direction. Trial 6 emphasized the inverse-degree reviewer graph and reduced pair weights. It lost on every task. All comparisons use validation data only.

# Validation results

Mean NDCG@10 over the six tasks rose from 0.06935 to 0.07971 in wave 1 and 0.08105 after wave 2. Each task used its own highest validation score.

| Catalog | Family | Starting score | Selected trial | Score |
| --- | --- | ---: | ---: | ---: |
| Instruments | GR | 0.0438063 | 3 | 0.0603940 |
| Instruments | SLM | 0.0531605 | 3 | 0.0622083 |
| Instruments | DNN | 0.0445871 | 3 | 0.0593638 |
| Music | GR | 0.0926217 | 3 | 0.1017961 |
| Music | SLM | 0.0910949 | 6 | 0.1012992 |
| Music | DNN | 0.0908327 | 6 | 0.1012460 |

The Patio pilot favored centered descriptions. Trial 1 added this signal and modest category and brand weights. It beat the starting score on each task. Trial 2 emphasized content. Trial 3 pooled forward, recent, reverse and same-day edge counts before applying the log transform. It also gave more weight to popularity and used the reviewer graph. It led all six tasks in wave 1.

Wave 2 tested a stronger popularity prior, separate additive edge scores and a catalog-specific blend. Trial 3 retained the lead on Instruments and Music GR. On Music SLM and DNN, trial 6 gained 0.00442 and 0.00363 over trial 3 with stronger text and attribute weights and a weaker popularity prior. Several weights changed together, so these results cannot isolate the contribution of one feature. Test performance remains unknown.

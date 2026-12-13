# Wave 2 validation

Trial 1 was the independent winner for all six tasks. The table gives the absolute change in validation NDCG@10 from that trial. Values are rounded to five decimals.

| Domain | Family | Trial 4 | Trial 5 | Trial 6 | Retain |
|---|---|---:|---:|---:|---:|
| Instruments | gr | −0.00539 | −0.00075 | −0.00170 | 1 |
| Instruments | slm | −0.00429 | −0.00070 | +0.00108 | 6 |
| Instruments | dnn | −0.00404 | −0.00031 | −0.00100 | 1 |
| Music | gr | +0.00356 | +0.00209 | +0.00029 | 4 |
| Music | slm | +0.00414 | +0.00230 | +0.00040 | 4 |
| Music | dnn | +0.00453 | +0.00347 | +0.00138 | 4 |

Trial 4 emphasized forward and recent transitions. It led all Music tasks and trailed trial 1 on all Instruments tasks. Trial 5 boosted product attributes and text agreement while retaining the first winner's edge weights. It showed the same split across domains, with smaller changes. Trial 6 softened weak links and partly restored target frequency before taking logs. It improved only the slm family on Instruments and made smaller gains than trial 4 on Music.

These comparisons evaluate bundles of changes. They cannot isolate the effect of any single signal or establish test performance.

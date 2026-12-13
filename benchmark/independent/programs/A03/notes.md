# Wave 2

Trial 1 was the independent winner for all six tasks. The second wave improved validation NDCG@10 for all three Music families and the Instruments SLM. The table retains trial 1 when no new proposal beat it.

| Domain | Family | Trial 1 | Trial 4 | Trial 5 | Trial 6 | Best trial |
|---|---|---:|---:|---:|---:|---:|
| Instruments | gr | 0.063176 | 0.062899 | 0.061191 | 0.059413 | 1 |
| Instruments | slm | 0.063925 | 0.064509 | 0.062039 | 0.060802 | 4 |
| Instruments | dnn | 0.062042 | 0.061889 | 0.060109 | 0.058295 | 1 |
| Music | gr | 0.102304 | 0.103515 | 0.101131 | 0.105362 | 6 |
| Music | slm | 0.100078 | 0.104411 | 0.101352 | 0.104003 | 4 |
| Music | dnn | 0.099305 | 0.104950 | 0.101529 | 0.104583 | 4 |

Trial 4 raised the popularity weight on Instruments and lowered it on Music. It also reduced the text contribution on Instruments and increased the description weight on Music. Trial 5 favored shared reviewers with shorter histories and boosted unusually strong text matches. It did not win a task.

The patio/same_day warning prompted trial 6 to remove the separate same-date bonus. This trial also rewarded forward links more than reverse links. It improved all three Music scores and lowered all three Instruments scores relative to trial 1. The comparison cannot isolate which change caused the difference. These are validation results only.

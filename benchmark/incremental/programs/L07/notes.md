# Reranking validation

The auxiliary Patio and MovieLens pilots favored normalized directed counts, with different results for three and five items. I blended both windows, added shared-reviewer, reverse and same-day edges, and scaled neural logits within each row. Wave 1 tested a balanced mix (1), stronger graph and popularity signals (2) and stronger content (3). Trial 1 led on five tasks. Trial 2 led on Instruments SLM.

Wave 2 tried an intermediate mix (4), pooled directional and same-day evidence before the final log (5), and emphasized shared reviewers and neural scores (6). The best mean validation NDCG@10 across tasks rose from 0.068730 at baseline to 0.082504 after wave 1 and 0.083922 after wave 2.

| Domain | Family | Winning trial | Validation NDCG@10 |
|---|---|---:|---:|
| Instruments | GR | 1 | 0.0637873 |
| Instruments | SLM | 4 | 0.0627491 |
| Instruments | DNN | 4 | 0.0610038 |
| Music | GR | 5 | 0.1050131 |
| Music | SLM | 5 | 0.1053198 |
| Music | DNN | 6 | 0.1056592 |

Trials 5 and 6 differed by less than 0.0004 on each Music task. Several weights changed together, so these results cannot isolate individual signal effects. Test performance remains unknown.

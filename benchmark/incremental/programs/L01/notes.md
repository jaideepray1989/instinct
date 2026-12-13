# L01 validation

The mean NDCG@10 across the six tasks rose from 0.068841 at the start to 0.082133 after wave 1 and 0.086740 after wave 2. Each mean uses the best score so far for each task.

The pilot results favored normalized pair counts in both datasets. The best history length differed across datasets. I combined five-item and three-item counts and used a small, standardized neural score. I varied the weight on shared reviewers, popularity, text, category and brand.

Wave 1 favored the balanced mix in trial 1 for Instruments and the stronger text and recent history mix in trial 3 for Music. Wave 2 tested separate weights by domain. Trial 4 improved Instruments DNN with more weight on popularity and recent pairs. Trial 5 improved all Music models with stronger directed pairs and less weight on popularity and text than trial 3. Several weights changed together, so these comparisons cannot isolate a single feature's effect.

| Task | Winning trial | Validation NDCG@10 |
| --- | ---: | ---: |
| Instruments GR | 1 | 0.0635970 |
| Instruments SLM | 1 | 0.0654803 |
| Instruments DNN | 4 | 0.0647455 |
| Music GR | 5 | 0.1090766 |
| Music SLM | 5 | 0.1089683 |
| Music DNN | 5 | 0.1085700 |

These are validation results. Test performance remains unknown.

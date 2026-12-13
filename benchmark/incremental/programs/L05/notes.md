# L05 validation notes

Mean validation NDCG@10 across the six tasks rose from 0.069351 to 0.082110 after wave 1 and 0.084404 after wave 2. These means use the best score so far for each task.

The pilots in KB.md favored normalized transitions on both datasets. The best history length varied, and the title-only gain varied by model. I mixed three- and five-item transitions with inverse-degree co-review counts. I standardized the learned logits within each user to limit scale differences across models. Wave 1 varied the balance between text, metadata and co-reviews. The graph-heavy trial 3 won five tasks. Trial 1, with more content weight, won Instruments DNN.

Wave 2 tested shared reviewers without order bonuses, pooled pair counts, and greater weight on recent directed pairs. Trial 6 won all three Music tasks. The Instruments winners varied. Trial 5 missed the Instruments SLM winning score by just 0.0000054. These changes varied multiple weights, so the scores cannot isolate the effect of any single feature.

| Domain | Family | Start | Best trial | Best NDCG@10 |
|---|---|---:|---:|---:|
| Instruments | GR | 0.0438063 | 5 | 0.0606340 |
| Instruments | SLM | 0.0531605 | 3 | 0.0603854 |
| Instruments | DNN | 0.0445871 | 1 | 0.0615880 |
| Music | GR | 0.0926217 | 6 | 0.1082671 |
| Music | SLM | 0.0910949 | 6 | 0.1081258 |
| Music | DNN | 0.0908327 | 6 | 0.1074230 |

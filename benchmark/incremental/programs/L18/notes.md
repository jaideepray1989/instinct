# Validation NDCG@10

The Patio pilot favored centered descriptions across all three models. Removing popularity or adding reviewer links gave mixed results there. I compared three combinations on the two target catalogs. Trial 2 led all six tasks in wave 1. It retained a positive popularity weight and combined directed links with shared reviewers. Mean NDCG@10 rose from 0.07020 to 0.07978.

Wave 2 compared more weight on popularity, shared reviewers, or text. Trial 5 led every task and raised the mean to 0.08243. It gave shared reviewers a weight of 2.4 and kept positive popularity weights of 1.5 for Instruments and 0.85 for Music. Each trial changed multiple weights, so the scores cannot isolate any one feature's effect.

| Trial 5 | GR | SLM | DNN |
| --- | ---: | ---: | ---: |
| Instruments | 0.0610320 | 0.0603228 | 0.0590129 |
| Music | 0.1056772 | 0.1039413 | 0.1045748 |

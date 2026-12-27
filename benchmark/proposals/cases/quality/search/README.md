# Quality · Search and reranking

[All cases](../../README.md) › [Quality](../README.md) · 16 cases

| Case ID | Question | Metric |
|---|---|---|
| `q04-reranker-distillation` | [How should an 8B reranker learn from a larger teacher and still score in one pass?](q04-reranker-distillation.md) | mean nDCG@10 over four suites |
| `q09-learned-sparse-product-search` | [What would improve top-ten hits in learned sparse product search?](q09-learned-sparse-product-search.md) | Hit@10 (%) |
| `q14-pointwise-reranker-objective` | [How can a passage reranker improve ordering while keeping a useful score cutoff?](q14-pointwise-reranker-objective.md) | BEIR nDCG@10 |
| `q15-legal-reranker-negatives` | [Which training negatives help a reranker find relevant legal provisions?](q15-legal-reranker-negatives.md) | NDCG on the CSAID benchmark |
| `q28-resume-vacancy-matching` | [How can cached résumé and job embeddings reproduce a language model’s grades?](q28-resume-vacancy-matching.md) | macro-F1 over eight dimensions |
| `q29-product-query-expansion` | [How can generated product queries add useful terms without drifting off topic?](q29-product-query-expansion.md) | irrelevant share of the top five generated queries |
| `oss-q007` | [What should a playbook index include beyond the question?](oss-q007.md) | NDCG@3 |
| `oss-q008` | [How should search match support queries that mix prose and code identifiers?](oss-q008.md) | NDCG@3 |
| `oss-q009` | [How much weight should repeated names carry in code search?](oss-q009.md) | NDCG@3 |
| `oss-q010` | [Which evidence field helps users find code by describing its behavior?](oss-q010.md) | NDCG@3 |
| `oss-q011` | [How can code search preserve relevance with just 384 bits per embedding?](oss-q011.md) | NDCG@3 |
| `oss-q012` | [How can search distinguish playbooks that share a parent topic?](oss-q012.md) | NDCG@3 |
| `oss-q013` | [How should a code search tool route queries across five repositories?](oss-q013.md) | NDCG@3 |
| `oss-q021` | [How should a retriever score a passage when only a few words match the query?](oss-q021.md) | NDCG@10 |
| `oss-q023` | [How can vector search recover near neighbors across index cell boundaries?](oss-q023.md) | NDCG@10 |
| `oss-q026` | [Which training negatives help a reranker reject misleading keyword matches?](oss-q026.md) | NDCG@10 |

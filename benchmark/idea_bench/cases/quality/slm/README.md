# Quality · Small language models (SLM)

[All cases](../../README.md) › [Quality](../README.md) · 15 cases

| Case ID | Question | Metric |
|---|---|---|
| `slm-q01` | [How can a 500M decoder use more weights with little extra work per token?](slm-q01.md) | unweighted mean across 11 downstream tasks (%) |
| `slm-q02` | [Which training strategy lowers loss at a 1B decoder’s inference budget?](slm-q02.md) | final held-out next-token loss (bits per byte) |
| `slm-q03` | [How should a narrow 48-layer decoder normalize its residual stream?](slm-q03.md) | lowest final validation perplexity among three seeds at the layout's selected peak learning rate |
| `slm-q04` | [How should a 142M decoder spend an extra vocabulary table’s worth of weights?](slm-q04.md) | final held-out next-token negative log-likelihood (nats per token) |
| `slm-q05` | [How can grouped-query attention improve accuracy with just two KV heads?](slm-q05.md) | mean zero-shot accuracy across eight multiple-choice tasks (%) |
| `slm-q06` | [Which recurrent mixer lowers perplexity on a blend of web text and Python?](slm-q06.md) | five-seed mean overall held-out Web+Python next-token perplexity |
| `slm-q07` | [Which recurrent state update improves zero-shot language understanding?](slm-q07.md) | average zero-shot accuracy (%) across nine language and commonsense tasks, using normalized accuracy where specified |
| `slm-q08` | [How should a router choose four of 32 experts to lower next-token loss?](slm-q08.md) | FineWeb next-token validation loss at 3,000 steps (nats) |
| `slm-q09` | [Which sparse decoder design lowers loss on 32K sequences at fixed compute?](slm-q09.md) | language-model validation loss on held-out FineWeb-Edu shards at 10^20 training FLOPs |
| `slm-q10` | [How should a 12-block decoder distribute expert capacity across layers?](slm-q10.md) | held-out language-modeling validation loss after the 20B-token pretraining run |
| `slm-q11` | [How should a 665M decoder handle positions and attention across 32K tokens?](slm-q11.md) | overall RULER score across 13 tasks at 32K (0–100) |
| `slm-q12` | [How can a recurrent model recall facts after reading a million tokens?](slm-q12.md) | mean RULER needle retrieval accuracy across six tasks at 1M tokens (%) |
| `slm-q13` | [How can a vision-language model judge spatial relations without labeled examples?](slm-q13.md) | CV-Bench Relation answer-letter accuracy on held-out folds (%) |
| `slm-q14` | [How should four item prediction slots learn to rank the next product?](slm-q14.md) | Toys test NDCG@10 ×100 |
| `oss-q004` | [How should a movie ranker combine title embeddings with viewing history?](oss-q004.md) | NDCG@10 |

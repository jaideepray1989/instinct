# Validation record

Read SASRec python/model.py for history pooling and tied item scoring, RQ-VAE modules/tokenizer/semids.py for semantic IDs, and HSTU configs/ml-1m/hstu-sampled-softmax-n128-final.gin for normalized retrieval. Used supplied semantic order for the first GR variants. Kept training within the fixed runner.

Mean of nine running best NDCG@10 values started at 0.03484.

1. Added frequency, centered title similarities and recency-weighted graph edges to learned scores. Graph gains were strongest on movies and music. Instruments favored title information. Mean reached 0.09489.
2. Reduced the graph weight on instruments. Varied degree normalization, direction and log compression. Trial 7 improved several tasks. Music GR trial 8 timed out. Mean reached 0.09642.
3. Moved the GR prior outside the two conditional scoring stages to reduce compute. Similarity through popular shared neighbors helped instruments. Weighting targets by history length had little benefit. Mean reached 0.09777.
4. Tested learned title similarity and attention to coherent items against rebalanced graph variants. Trial 18 won all movie and music tasks. Instrument winners were GR 20, SLM 3 and DNN 19. Mean reached 0.10068.

These are selected validation scores from one seed. Small differences may reflect noise.

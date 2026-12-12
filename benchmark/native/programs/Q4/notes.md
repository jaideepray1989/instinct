# Q4 validation study

I read RecBole SASRec (shared item embeddings and full-catalog scoring), HSTU's ML-1M configuration (dropout and normalization), and ColBERT's normalized similarity and late interaction. I used the starter family networks as learned residuals over item-pair features. A weighted embedding bag aggregates those features without a dense history-by-catalog tensor.

1. Normalized transition counts plus popularity beat the starter across all tasks. Adding a strong title similarity kernel hurt, particularly on music. Music SLM went from .0174 to .0829 without the fixed title kernel.
2. I reduced the neural scale and tested directionality, within-event counts from matching prefixes, and two-hop smoothing. Trial 7 with weak reverse edges won for MovieLens and music. Instruments preferred symmetric edges and smoothing (SLM .0630). Matching short prefixes may merge unrelated events.
3. I varied train and query decay, graph sharpening and row normalization. Faster decay helped MovieLens across families (trial 12, .1121 to .1204). Music changed little. Instruments DNN reached .0633 with sharper edges.
4. I tested shorter windows on MovieLens, retained symmetric smoothing on Instruments, and checked whether the smoothed target-to-history frequency ratio improved ranking.
   Very fast decay hurt. Trial 20 improved all music models (.1011 to .1040), but multiple settings changed together.

Mean best validation NDCG@10 was 0.09419 versus 0.03518 at trial 1. One seed and validation selection limit claims about generalization.

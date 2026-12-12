# Next-event recommendation

I consulted HSTU's ml-1m large configuration for normalized dot products, ColBERT's colbert.py for token similarity pooling, and RecBole's sasrec.py for positional context and tied readouts. I used weighted means of pair scores to avoid materializing all candidate scores for each token. Each starter family learns a residual with the original cross entropy. All additional item statistics come from training.

1. A smoothed popularity prior, centered title cosine and symmetric recency-weighted pair counts helped together. Trial 5 reached .107–.113 on MovieLens, .057–.058 on Instruments and .060–.063 on Music.
2. I varied direction, popularity strength and recency, added pairs from distinct short prefixes, and tested second-order similarities. Shorter query memory won on MovieLens (.119) and narrowly on Instruments (.060–.061). Music favored weaker popularity and expanded pairs (.088–.092).
3. I tested shorter pair windows and directional variants on MovieLens. For Amazon I tested stronger pair evidence and a low-count bonus in case minimum-frequency filtering affects sparse items.
   Moderate direction improved all families on MovieLens (trial 13, .125–.128) and Amazon (trial 12, .061–.062 Instruments and .102–.104 Music). A strong rare-item bonus hurt.
4. I varied forward weight and tested target propensity, regularized normalization, and less text. MovieLens retained trial 13. Regularizing sparse pair norms gave Instruments .063 (trial 19). More pair weight and less text gave Music .105–.108 (trial 20). Small differences may reflect validation noise. Training losses include the training rows in aggregate pair statistics, so they overstate performance on unseen pairs.

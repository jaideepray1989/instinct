# Q2 observations

I read RecBole SASRec and GRU4Rec, SASRec Result_Norm, the HSTU ML-1M config, and ColBERT modeling/colbert.py. The full-sort item dot product and normalized representations informed scoring. I used pooled similarities in place of MaxSim to bound memory. These references did not test the hybrid here.

1. Added log popularity, lag-weighted training pair counts and centered title similarity to each learned family. Trial 5's stronger recent forward links helped movies (~.120) and music (~.099). Instruments peaked near .059.
2. Varied movie lags and tested prefix co-occurrence on Amazon. Music reached ~.103 with moderate prefix weight and mostly forward transitions. Heavy prefix weighting hurt instruments. Movie scores plateaued near .120.
3. Transition-profile cosine raised instruments to ~.062. Movies lost ground. Six music diffusion fits timed out, but a mild target-frequency adjustment without diffusion reached ~.104.
4. Removed the separate title kernel and used 20% dropout. Kept diffusion only for instruments. All fits completed. Mild negative trend with slower transition decay reached .121 on two movie families. Neither Amazon domain improved. Single-seed results cannot resolve small differences or isolate the effects of bundled edits.

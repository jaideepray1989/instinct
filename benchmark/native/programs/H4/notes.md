Read RecBole on prefix windows, SASRec on sequence caps and masking, OneRec on semantic codes, and ColBERT on normalized projections. Kept the starter decoders and used the full 20-item cap. Applied the normalization idea to centered titles.

Wave 1 compared log popularity, symmetric item counts and title residuals. Counts lifted all nine tasks. Titles were mixed on music and films and hurt instruments.
Wave 2 tested decay, smoothing, cosine diffusion and row scaling with smaller neural residuals. Decay of 0.86 and a 0.6 reverse weight raised films to 0.125–0.127 and music to 0.102–0.104. Instruments gains were small.
Wave 3 separates distance decay during pair counting from recency at scoring, and tests directionality.
Wave 3 found that 0.45 decay reduced film and music scores relative to trial 7. Instruments benefited slightly from full counts with shorter query context for GR and DNN.
Wave 4 retained moderate query decay and varied popularity, title similarity, cosine diffusion and source weighting. Film winners reached 0.130–0.134 and music 0.107–0.109. Instruments remained at 0.059–0.061. Small differences among these variants need confirmation with other seeds.

# U4 experiments

I used study.md and outcomes.md for the auxiliary evidence on learning rate, pair normalization, recency and title similarity. I also reviewed SASRec, ColBERT, RQVAE and OneRec notes for context. The starter heads remain trainable with their original losses. Inference adds training-only item statistics and title similarity to the neural logits.

- Wave 1 used AdamW at 0.01. Adding reverse links and discounting older events (4) beat directed counts with title and popularity (2) in all nine tasks.
- Wave 2 tested centered titles, two-hop propagation, adjacent prefix edges and stronger recency. MovieLens benefited from recent mostly directed edges (10, 0.122–0.126). Neither Amazon dataset consistently beat wave 1.
- Wave 3 kept recent MovieLens edges and tried shared-target links and graph diffusion. The added links gave little gain. Instruments favored a smaller scale and weaker frequency correction (13–14, about 0.059). Music still favored trial 4. An incoming-to-outgoing frequency bonus hurt MovieLens and Music.
- Wave 4 tested the reverse frequency preference, stronger individual edges, and dropout. Instruments kept the smaller graph scale. MovieLens retained more recent edges than Music.
  Music improved across all heads with recent two-hop evidence and less title weight (17, about 0.108). Instruments reached about 0.061 with weaker count normalization. MovieLens stayed near 0.125.

Mean of the nine best validation scores was 0.09838. One seed was available, so small differences remain uncertain.

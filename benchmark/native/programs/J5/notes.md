# J5

Used TASK.md, starter.py and protocol.py. No optional references were present.

1. Added degree-normalized prefix-to-target counts, popularity, seen-item masking and recency to neural scores. The neural heads learn residuals. Music rose from 0.016–0.018 to 0.100–0.104 with title similarity. ML100K favored a shorter window with directional transitions.
2. Tried log compression and two-hop graph diffusion. GR uses a group score plus the log partition over conditional slots as the first-token logit. The partition cancels in joint scoring. Stronger normalization helped movies (trial 8). Diffusion helped instruments (9–10), but music lost accuracy.
3. Added title evidence separately after removing frequently repeated vectors. Mixed linear and log graph scores for music. Trial 15 reached 0.107–0.111 there. Instruments reached about 0.064. Movie SLM peaked at 0.128 with stronger degree correction.
4. Tested smaller popularity weights with diffusion for Amazon and varied shrinkage under stronger degree correction for movies.
   Music improved to 0.110–0.113 with less popularity weight (17 and 20). Instruments improved slightly to 0.064–0.065. Trial 17 gave the highest movie GR and DNN scores. The small differences between nearby settings are uncertain with one validation seed.

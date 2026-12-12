# Next-event ranking

All 180 fits completed. Mean best validation NDCG@10 over nine tasks rose from 0.08774 after wave 1 to 0.09363, 0.09644 and 0.09952 in later waves. These are single-seed validation results. No held-out test estimates were available.

I used study.md and outcomes.md for the learning rate and frequency-normalized pair prior, recbole.md for prefix conventions, onerec.md for code mapping context and colbert.md for item-level matching motivation. I kept each starter network active and combined its logits with training-only item statistics at inference.

1. Trial 4 combined decayed counts, reverse edges and title similarity. It led eight tasks. The longest, most title-heavy setting lost ground.
2. Shorter effective histories and lighter reverse edges helped movies. Trial 6 also led music. Two-hop diffusion showed no consistent gain.
3. I added co-target counts for matching prefixes of length at least two. These are approximate because different users can share prefixes. Strong weighting worked best on instruments (trial 13), but movies favored light weighting. A squared title kernel did not help.
4. I varied query decay separately from training decay and adjusted prior weights. Movies reached 0.123–0.126 and music about 0.110. Instruments retained trial 13 across families. Several settings were close, so the exact winning coefficients may not transfer.

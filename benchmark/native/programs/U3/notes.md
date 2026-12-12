Used study.md and outcomes.md for learning rate, balanced pair counts and title similarity, with hstu.md on validation, onerec.md on code coverage and colbert.md on normalized title matching. All scores are validation NDCG@10 under a single seed.

Wave 1. Mixed the starter with recency-weighted forward and reverse pair counts. Trial 3 lifted MovieLens to .114–.119 and music to .103–.107. Instruments peaked at .054 with SLM. Heavy inverse popularity hurt. Trial 5 music GR timed out.
Wave 2. Added simultaneous targets and tested smaller pair weights. Replaced dense history products with embedding bags and reduced neural width to 16 to stay in budget.
Trial 10 won MovieLens (.123–.124), trial 7 won music (.111–.114), and instruments improved to .063–.067 with a stronger popularity prior and smaller count multiplier.
Wave 3. Used the winning configurations to test target-to-prefix frequency ratios, neighbor propagation and excluding known items in the training loss.
No consistent gain from trend or propagation. The best MovieLens DNN rose only .00025 to .12398. Music favored trial 7 across families.
Wave 4. Kept the wave 2 models and tested nonlinear pair weighting, smoothing unreliable low-frequency counts, and extra co-occurrences between prefix items.
Prefix co-occurrence helped MovieLens DNN but hurt both Amazon tasks. Strengthening large edges slightly improved music across families. Small gains remain uncertain without new seeds.
Mean of nine best validation scores 0.100824
ml100k gr trial 18 0.12356
ml100k slm trial 10 0.12423
ml100k dnn trial 18 0.12635
instruments gr trial 14 0.06482
instruments slm trial 16 0.06726
instruments dnn trial 14 0.06395
music gr trial 16 0.11372
music slm trial 16 0.11185
music dnn trial 16 0.11169

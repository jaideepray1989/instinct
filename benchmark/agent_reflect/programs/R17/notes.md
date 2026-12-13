# R17 validation notes

The Patio results favored centered description similarity across model families. Trial 1 isolated that addition. Music gained 0.0041 to 0.0050 NDCG@10. Instruments lost 0.0005 to 0.0014.

Patio also warned that related signals can count the same evidence twice. Trial 2 pooled pair strengths before taking a single logarithm and adjusted the other weights. It led all six tasks in wave 1. The result cannot establish which edge types helped. Trial 3 put more weight on text, recency and item frequency. It fell below the starter on Music.

Trial 4 held the rest of trial 2 fixed. Removing descriptions improved Instruments by 0.0021 to 0.0033. Raising their weight improved Music by 0.0005 to 0.0011.

Trial 5 led all six validation tasks. On Instruments it favored popular items and reduced title weight. On Music it favored directional pairs and lowered the explicit popularity prior. Trial 6 favored shared reviewers and ranked below trial 5. These comparisons involve multiple changes and do not isolate their effects. Test performance is unknown.

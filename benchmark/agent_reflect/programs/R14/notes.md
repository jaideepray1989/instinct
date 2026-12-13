# Validation notes

The starter uses only forward pairs. I pooled pair counts before taking a log so a shared reviewer could supply evidence even without a forward transition. I also tested stronger text and metadata weights in trial 2 and a stronger popularity prior with more neural weight in trial 3.

All three variants beat the starter in every task. Trial 1 won all three Music tasks and Instruments GR. Trial 3 won Instruments SLM and DNN. This led me to lower the popularity weight for Music and increase it for Instruments in trial 4. I also reduced the neural weight. Trial 5 favored recent forward transitions. Trial 6 relied more on shared reviewers and used content more heavily for weakly connected pairs.

Trials 4 and 5 improved all Music tasks over trial 1. Trial 4 led on GR by only 0.000014 over trial 5, and trial 5 led on SLM and DNN. No second-wave trial improved the best first-wave results on Instruments. The mean of the best validation NDCG@10 per task rose from 0.06908 at the start to 0.08404 after wave 1 and 0.08576 after wave 2. Several weights changed together, so the results do not isolate the effect of any single signal. Test performance is unknown.

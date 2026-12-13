# A08 validation findings

Trial 6 won all three Music tasks. Trial 3 from wave 1 retained all three Instruments tasks. All 18 wave 2 evaluations completed without errors.

| Task | Wave 1 winner | Wave 1 NDCG@10 | Best wave 2 trial | Wave 2 NDCG@10 | Change |
|---|---:|---:|---:|---:|---:|
| instruments/gr | 3 | 0.061143 | 4 | 0.060924 | −0.000219 |
| instruments/slm | 3 | 0.061902 | 4 | 0.061184 | −0.000718 |
| instruments/dnn | 3 | 0.062814 | 5 | 0.062812 | −0.000002 |
| music/gr | 1 | 0.105457 | 6 | 0.107703 | +0.002246 |
| music/slm | 1 | 0.105049 | 6 | 0.106700 | +0.001651 |
| music/dnn | 1 | 0.104311 | 6 | 0.107152 | +0.002841 |

Trial 4 increased the weight on shared reviewers. Trial 5 pooled overlapping edge counts, discounted links to popular candidates and rewarded strong title matches. It improved all Music tasks and came close to the Instruments DNN winner.

The patio/same_day warning motivated trial 6. It removed the explicit same-date term and gave more weight to recent, forward transitions. Other weights also changed, so the validation gains cannot be attributed to removing the same-date term alone.

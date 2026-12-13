# Wave 2 validation

Trial 6 improved five of six prior winners. It increased popularity and forward transition weights. On instruments it also retained the raw neural logits and pooled counts from trial 1. On music it kept the separate edge signals from trial 3. The gains were larger and more consistent on instruments. Music DNN still favored trial 3.

| Task | Best prior trial | Prior NDCG@10 | Trial 4 | Trial 5 | Trial 6 |
|---|---:|---:|---:|---:|---:|
| instruments/gr | 3 | 0.058924 | 0.059622 | 0.050136 | 0.060071 |
| instruments/slm | 1 | 0.059156 | 0.059846 | 0.048963 | 0.063471 |
| instruments/dnn | 1 | 0.060478 | 0.058626 | 0.049246 | 0.063657 |
| music/gr | 3 | 0.105500 | 0.103783 | 0.097527 | 0.106017 |
| music/slm | 3 | 0.105282 | 0.103673 | 0.096855 | 0.105514 |
| music/dnn | 3 | 0.104751 | 0.103197 | 0.097243 | 0.104561 |

Trial 4 emphasized shared reviewers and beat the prior winner on two instruments tasks. Trial 5 further boosted weak reviewer links and pooled transition counts. It fell below every prior winner. Several weights changed together, so these comparisons cannot isolate the effect of one signal. Test performance is unknown.

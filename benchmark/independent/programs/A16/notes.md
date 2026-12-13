# A16 wave 2

Trial 1 was the independent first-round winner in all six tasks. Trial 4 gave more weight to co-review links and reduced the contribution from text and neural scores. Trial 5 emphasized recent forward transitions. Trial 6 tested stronger bonuses for close text matches and links observed in both directions.

| Task | Trial 1 | Trial 4 | Trial 5 | Trial 6 | Selected trial |
| --- | ---: | ---: | ---: | ---: | ---: |
| instruments/gr | 0.063176 | 0.062565 | 0.057959 | 0.059543 | 1 |
| instruments/slm | 0.063925 | 0.065083 | 0.059890 | 0.060310 | 4 |
| instruments/dnn | 0.062042 | 0.062151 | 0.055951 | 0.058883 | 4 |
| music/gr | 0.102304 | 0.103481 | 0.106731 | 0.102929 | 5 |
| music/slm | 0.100078 | 0.103814 | 0.106869 | 0.103966 | 5 |
| music/dnn | 0.099305 | 0.103924 | 0.106944 | 0.103859 | 5 |

Trial 5 raised validation NDCG@10 for all Music families and lowered it for all Instruments families. Trial 4 narrowly improved Instruments SLM and DNN, while trial 1 retained the lead for Instruments GR. The small Instruments gains may reflect validation noise. These comparisons measure joint changes in weights and do not isolate the contribution of any single feature.

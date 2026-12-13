# Wave 2 validation

Five of six tasks improved over their first-round winners. The table reports validation NDCG@10 changes from the best independent first-round result for each task.

| Task | Round 1 trial | Trial 4 | Trial 5 | Trial 6 |
|---|---:|---:|---:|---:|
| Instruments GR | 3 | −0.005699 | −0.000781 | −0.005539 |
| Instruments SLM | 1 | −0.005572 | +0.004634 | −0.000794 |
| Instruments DNN | 1 | −0.006366 | +0.000877 | −0.005862 |
| Music GR | 3 | −0.001284 | −0.001168 | +0.000322 |
| Music SLM | 3 | −0.002150 | −0.000846 | +0.000515 |
| Music DNN | 3 | −0.001313 | −0.000436 | +0.000949 |

Trial 4 increased the weight of reviewer overlap and lost ground on all tasks. Trial 5 increased the popularity weight and kept each task's preferred way of combining counts. It improved both Instruments models that pooled counts. Instruments GR retained trial 3. Trial 6 pooled recent and forward counts, emphasized directed transitions and rewarded strong text matches. It improved all Music models by small margins. These comparisons test bundles of changes, so they cannot isolate individual effects or establish test gains.

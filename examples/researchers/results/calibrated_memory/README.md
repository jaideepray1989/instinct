# Three paired Astra Max draws on Hard Discovery

The original ranked bank remains the recommended starting point. The calibrated bank gained 0.010 points on sets and lost 0.082 on DNN and 0.045 on GR. Across all 35 tasks it finished 0.023 points behind the original. A paired task bootstrap gives a 95% interval of −0.072 to +0.013 points for that difference.

## Mean Instinct points

Each row averages three research draws per task, with seven tasks per architecture. Both differences subtract a control score from the calibrated score. Differences are calculated before rounding.

| Architecture | Matched Max (N) | Original ranked (M) | Calibrated ranked (R) | R − N | R − M |
|---|---:|---:|---:|---:|---:|
| DNN | 6.406 | 6.121 | 6.040 | −0.366 | −0.082 |
| GR | 3.616 | 3.924 | 3.879 | +0.262 | −0.045 |
| Sets | 7.399 | 7.500 | 7.510 | +0.111 | +0.010 |
| SLM | 3.080 | 14.981 | 14.981 | +11.901 | 0 |
| Tabular | 39.042 | 46.944 | 46.944 | +7.902 | 0 |
| DNN, GR and sets | 5.807 | 5.848 | 5.809 | +0.002 | −0.039 |
| All 35 | 11.909 | 15.894 | 15.871 | +3.962 | −0.023 |

The advantage over matched Max came almost entirely from unchanged SLM and tabular decisions. On the 21 targeted tasks R gained 0.002 points versus N with a 95% interval of −0.563 to +0.435. This benchmark gives little evidence that the revisions improve the targeted architectures.

## Comparison design

The three independently elicited Astra Max trajectories, including the control decisions, came from an earlier study of these known tasks. Earlier scores informed the choice of revisions. Each policy had 37 proposal slots across 35 tasks, two attachment variants each before screening, and six actual experiments per task. N generated additional candidates from training examples and the two opening plans without a supplied KB. The two memory arms had the same paper IDs and plan-aware recall and reflection. The [calibrated bank](../../calibrated_blocks/) changed five blocks per targeted architecture. Fresh Astra Max contexts adapted, screened and anonymously ranked these options per draw. The other 20 tasks reused the original ranked decisions. Development time and model tokens could differ.

All arms shared edits 1–5. After four edits, the reviewer chose the sixth while the fifth was still untested. Validation then selected the best eligible model, including the original incumbent. The revised sixth programs changed the final architecture in 22 of 45 affected sessions. On DNN scarcity, validation kept the incumbent in all three revised sessions. The original ranked sessions selected their sixth experiments. This cost the revision 0.650 points on that task. Sets outlier rejection gained 0.094 points.

All 315 sessions were locked before scoring. Each draw used two fresh matched panels with three paired refits per panel. Identical computations were shared. All 1,890 budgeted edits were valid. Scoring uses the official [Hard Discovery rule](../../../../benchmark/autoresearch/challenge.py). Higher is better.

## Inference and data

Use the 35 task means of the paired differences. Two-sided exact signed-rank tests use midranks and drop zero differences. Holm-adjusted p-values across the two primary comparisons were 0.0133 for R against N and 0.4961 for R against M. The nominal 95% intervals use 100,000 task bootstrap resamples. The family tests are descriptive. With only seven tasks per family, no two-sided signed-rank test can meet the first Holm threshold across ten comparisons. Flipping whole architecture families gives p = 0.25 and p = 0.50 respectively. The conclusions are limited to these known tasks and three draws.

- [Paired scores](paired.csv) include the task, draw, selected edit (0 for the incumbent), sixth-experiment choice, confirmation and severe-regression flags. Each row contains all three policies.
- [Task means](tasks.csv) include each paired difference by draw. [Family results](families.csv) use task means for wins, ties and losses. The columns starting with `pair_vs_` count individual task and draw pairs.
- [Primary and secondary tests](tests.csv) include raw p-values, adjusted p-values, mean sign flips and exact signs. The [additional control comparison](controls.csv) uses M minus N and is exploratory.

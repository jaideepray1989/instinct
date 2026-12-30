# Can another vote change the result?

The [paired private study](../replication/README.md) found a +0.590 Instinct point average over matched Max. Its exact two-sided signed-rank p-value was 0.1484. The paired mean interval was −0.004 to +1.434 points. That study is closed. Neither the public diagnostics below nor the hypothetical design calculations supply a new test of superiority.

## How much can selection recover?

We use the 376 eligible choices measured in the [ranking-layer audit](README.md) on the familiar public validation split. The first five experiments stay fixed. A choice receives the score of the best model retained after six edits including the incumbent. We vary the sixth choice within each existing menu. Averaging its minimum and maximum over three draws gives endpoints for a task. Each endpoint is attainable with hindsight, though intermediate scores need not be. A real reviewer cannot inspect the outcomes.

| Comparison on all 14 tasks | Mean validation NDCG@10 difference | Wins / ties / losses | Mean without Intent Blend |
| --- | ---: | ---: | ---: |
| Expanded ranked vs matched Max, recorded votes | +0.0006314 | 4 / 6 / 4 | −0.0000238 |
| Best expanded option vs Max's recorded vote | +0.0006726 | 6 / 5 / 3 | +0.0000206 |
| Best expanded option vs best Max option | +0.0004838 | 5 / 4 / 5 | −0.0001664 |
| New layers vs matched Max, recorded votes | +0.0004611 | 2 / 7 / 5 | −0.0000398 |
| Best new layer option vs Max's recorded vote | +0.0005092 | 4 / 6 / 4 | +0.0000121 |
| Best new layer option vs best Max option | +0.0003204 | 3 / 4 / 7 | −0.0001749 |

All 14 tasks contribute to the primary descriptive averages. Intent Blend is shown because it was the largest contributor in the earlier replication. The tool reports **all** single-task omissions. The vote optimizer works separately on each draw. Ties use absolute tolerance 1e−12.

- In 23 of 42 expanded ranked menus, **every available sixth choice led to the same retained score**. In 12 more the reviewer already attained the highest retained score. Seven menus had a missed gain. A perfect vote could add at most 0.0000412 on this split.
- Veto, Coupled Signals and Organic Click still trail Max's recorded vote on the three-draw mean even when expanded memory sees every sixth result. Improving those means requires changing the proposals or the earlier search.
- With the best available option on both sides, expanded memory trails on DNN by 0.0001116 and leads on GR by 0.0010792. The combined margin reverses without Intent Blend. A broad improvement would need stronger candidates on other tasks.

The observed difference splits exactly into the difference between the two best available scores and the difference in how much each reviewer missed. For expanded ranked, the two terms are +0.0004838 and +0.0001476. The terms are descriptive. Each workflow has its own code and votes. This decomposition cannot measure the causal effect of memory, extrapolate beyond these menus, or establish a bound on private performance.

## Planning an independent comparison

The current DNN and GR Hard Discovery collection has seven tasks of each kind. All have been used for development. New refits, bootstrap draws and repeated researchers on a familiar task do not increase the number of independent tasks.

The [design calculator](../../paired_design.py) takes only hypothetical assumptions. For each independent task let *z* be the probability of an exact zero difference. Among nonzero differences let *q* be the chance the new method wins, independent of magnitude. Suppose absolute differences are distinct. With *m* nonzero differences, the negative rank sum adds each rank from 1 through *m* independently with probability 1 − *q*. The program computes its full distribution with integer weights. Under fair signs it finds the largest lower tail whose doubled probability is strictly below 0.05. It evaluates this event under *q*, then averages over a binomial count of nonzero tasks.

| Independent tasks | No ties | 25% ties | 50% ties |
| ---: | ---: | ---: | ---: |
| 14 | 39.2% | 28.8% | 17.3% |
| 28 | 66.5% | 53.8% | 38.0% |
| 42 | 83.8% | 71.8% | 53.6% |
| 56 | 92.7% | 83.7% | 66.4% |
| 84 | 98.7% | 95.1% | 83.5% |

These examples assume *q* = 75%. Each percentage is the probability of rejection in the positive direction using a two-sided exact signed-rank test. Fewer than six nonzero tasks cannot pass that threshold even with unanimous wins. A separate positive-mean requirement can lower the probability. It coincides with the directional test when magnitudes are proportional to rank. Dependence among tasks, repeated absolute magnitudes and a relationship between effect size and sign can all change these figures. The assumptions are scenarios, not estimates from the previous results or a guarantee of success.

For a future study, choose a practically meaningful effect and a fixed sample size before scoring. Use independently held, unseen problem families with a frozen researcher pair, matched information access and matched proposal opportunities. Group related variants before analysis. Predeclare one primary contrast, the scoring rule, handling of failed trials and the stopping rule. Keep the result separate from development runs and publish it regardless of direction.

## Reproduce locally

Run these commands at the repository root using Python 3.12. The tools require only the standard library.

```bash
python -m examples.researchers.results.rank_layers.opportunity /tmp/instinct-bounds
python -m examples.researchers.paired_design --tasks 14 28 42 56 84 --win 0.75 --zero 0 0.25 0.5
python -m unittest tests.test_paired_design
```

The first command checks the archive and writes draw, task and family tables. X denotes the expanded ranker, L denotes the two new layers and Max is the matched independent author. The `actual_gap` column compares recorded votes. The `upper_vs_vote` column leaves Max's decisions unchanged. The `menu_gap` column gives both sides their maximum. The `voter_gap` column measures Max's missed gain minus the other reviewer's missed gain. All differences favor the memory arm when positive.

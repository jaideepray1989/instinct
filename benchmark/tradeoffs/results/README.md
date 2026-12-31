# How much did memory help?

**Across 24 problems, Guided gained 0.052 points over Plain. Ranked gained 0.021.** Of the two memory policies, only Guided’s conditional interval excluded zero. The advantage came from the original web and video tasks. On the 12 additional problems, Plain had the highest average and neither memory policy showed a clear benefit.

[Run the suite](../README.md) · [Study protocol](../PROTOCOL.md) · [Conflict counts](conflicts.csv) · [Validation choices](locks.jsonl) · [Held-out scores](scores.jsonl) · [Cluster statistics](audit.jsonl)

## All 24 ranking problems

| Policy | Proposals after the shared model | Mean points | Δ vs Plain | Conditional 95% interval for Δ | Wins / ties / losses |
|---|---|---:|---:|---:|---:|
| Shared | None | 51.601 | -0.102 | [-0.153, -0.050] | 10 / 0 / 14 |
| Plain | Six distinct random architectures | 51.703 | — | — | — |
| Ranked | First five from Plain, memory for the sixth | 51.724 | +0.021 | [-0.002, +0.045] | 12 / 5 / 7 |
| Guided | First two from Plain, memory for up to four | 51.755 | +0.052 | [+0.024, +0.081] | 15 / 1 / 8 |

The researcher is a deterministic program that retrieves from the [700-record library](../../../examples/research_memory/mechanisms.md) and applies rules for reflection. The comparison includes the researcher’s domain hints. It uses no hosted model. All three search policies get six experiments per draw and can train the same architectures.

The score equally averages the 20%, 50% and 80% priorities for the first objective, three paired draws and 24 problems. Both objectives share one ordering. Differences use full precision and are in NDCG points on a 0–100 scale. They do not establish a change in online engagement, sales or delivery times.

## How did the new problems change the result?

| Setting | Shared | Plain | Ranked | Guided | Δ Ranked | Δ Guided |
|---|---:|---:|---:|---:|---:|---:|
| Web search | 43.220 | 43.533 | 43.551 | 43.598 | +0.019 | +0.066 |
| Click gallery | 48.255 | 48.017 | 48.162 | 48.241 | +0.145 | +0.224 |
| Autoplay | 57.333 | 57.325 | 57.323 | 57.374 | -0.002 | +0.049 |
| Retail | 59.042 | 59.135 | 59.113 | 59.114 | -0.023 | -0.021 |
| News | 47.081 | 47.095 | 47.077 | 47.095 | -0.018 | 0.000 |
| Delivery | 54.677 | 55.114 | 55.120 | 55.110 | +0.006 | -0.003 |
| Original 12 | 49.603 | 49.625 | 49.679 | 49.738 | +0.054 | +0.113 |
| Added 12 | 53.600 | 53.781 | 53.770 | 53.773 | -0.012 | -0.008 |
| All 24 | 51.601 | 51.703 | 51.724 | 51.755 | +0.021 | +0.052 |

Both memory policies beat Plain on six of the 12 new tasks and lost on six. Each setting contains four problems. Raw scores depend on the number of candidates, cutoff and target sparsity, so compare policies within a row.

For the 12 new problems alone, Ranked changed the score by **−0.012** points with a conditional 95% interval of [−0.048, +0.025]. Guided changed it by **−0.008** [−0.043, +0.026]. Both gained on draws 202 and 303, but lost more on draw 101. These intervals use only the three added sources and weight each task by 1/12.

Among the new problems, both memory policies gained most on **reach versus cart users** and lost most on **reach versus buyers**. In delivery, identifying long dispatch times versus long transit times produced different best orders on 88.6% of held-out lists. Guided beat Plain by 0.095 points on that task.

![Held-out advantage or loss for Ranked and Guided on all 24 problems relative to Plain](tradeoffs.svg)

## Each pair and its conflict rate

The last column gives the share of test groups where no candidate was best on both objectives. A shared winner counts as agreement even when there are ties. The eligibility screen for the 12 new problems used the training split. In the original click tasks, a positive downstream event requires a click, so the objectives always share a winner. Their scores can still differ when a model tries to predict which clicks lead to long views. [All three splits](conflicts.csv) are included.

| Pair | Shared | Plain | Ranked | Guided | Δ Ranked | Δ Guided | Disagree |
|---|---:|---:|---:|---:|---:|---:|---:|
| web.relevance-dwell | 43.400 | 43.678 | 43.708 | 43.691 | +0.030 | +0.012 | 85.0% |
| web.relevance-query_clicks | 42.083 | 42.044 | 42.069 | 42.365 | +0.025 | +0.320 | 33.5% |
| web.relevance-url_clicks | 44.681 | 44.832 | 44.854 | 44.832 | +0.022 | 0.000 | 80.9% |
| web.query_clicks-dwell | 42.716 | 43.575 | 43.575 | 43.505 | 0.000 | -0.070 | 43.4% |
| gallery.click-long_view | 44.062 | 44.120 | 44.148 | 44.193 | +0.028 | +0.072 | 0.0% |
| gallery.click-completion | 53.191 | 52.827 | 52.827 | 53.155 | 0.000 | +0.328 | 0.0% |
| gallery.click-seconds | 44.793 | 44.470 | 44.982 | 44.926 | +0.511 | +0.456 | 0.0% |
| gallery.completion-seconds | 50.975 | 50.649 | 50.692 | 50.690 | +0.042 | +0.040 | 1.6% |
| feed.long_view-completion | 63.768 | 63.817 | 63.817 | 63.791 | 0.000 | -0.026 | 0.0% |
| feed.long_view-like | 50.884 | 50.994 | 50.986 | 51.165 | -0.008 | +0.171 | 1.6% |
| feed.seconds-completion | 61.131 | 61.136 | 61.136 | 61.149 | 0.000 | +0.014 | 23.4% |
| feed.seconds-like | 53.548 | 53.354 | 53.354 | 53.390 | 0.000 | +0.036 | 3.3% |
| retail.reach-carts | 61.829 | 61.918 | 62.052 | 62.076 | +0.134 | +0.157 | 31.3% |
| retail.reach-buyers | 62.311 | 62.317 | 62.123 | 62.037 | -0.194 | -0.280 | 13.6% |
| retail.carts-returning_viewers | 50.894 | 50.998 | 50.998 | 51.066 | 0.000 | +0.068 | 28.7% |
| retail.new_viewers-returning_viewers | 61.135 | 61.308 | 61.277 | 61.277 | -0.031 | -0.031 | 53.6% |
| news.points-breadth | 47.135 | 47.108 | 47.049 | 47.112 | -0.059 | +0.005 | 22.3% |
| news.points-speed | 46.922 | 46.814 | 46.846 | 46.878 | +0.032 | +0.064 | 44.6% |
| news.points-depth | 47.918 | 47.916 | 47.908 | 47.884 | -0.007 | -0.031 | 25.7% |
| news.speed-depth | 46.347 | 46.544 | 46.505 | 46.505 | -0.039 | -0.039 | 23.3% |
| delivery.dispatch-poor_review | 46.767 | 46.761 | 46.716 | 46.749 | -0.045 | -0.013 | 39.4% |
| delivery.wait-poor_review | 57.857 | 58.118 | 58.122 | 58.129 | +0.004 | +0.011 | 38.1% |
| delivery.dispatch-transit | 70.854 | 70.718 | 70.761 | 70.813 | +0.043 | +0.095 | 88.6% |
| delivery.late-dispatch | 43.232 | 44.858 | 44.880 | 44.751 | +0.022 | -0.107 | 15.1% |

## What did the ranking trade away?

On **product reach versus buyers**, Guided gained 0.707 points for reach but lost 1.597 points for buyers when the two targets were weighted equally. That cost 0.445 utility points. Its average deficit across priorities was 0.280 points. The scores measure how well the model ranked items by each outcome.

For **dispatch versus transit**, increasing the weight on dispatch from 20% to 80% lifted Guided’s dispatch score from 52.281 to 58.968. Its transit score fell from 86.922 to 77.228. Here a high score means the model identified the orders with long delays.

Each cell gives left / right held-out points for Guided at the indicated left priority. Increasing the priority changes which architecture and blend win validation. The test results can occasionally move in the opposite direction.

| Pair | 20% | 50% | 80% |
|---|---:|---:|---:|
| web.relevance-dwell | 28.006 / 53.438 | 31.358 / 51.315 | 44.067 / 30.654 |
| gallery.click-long_view | 44.878 / 42.874 | 45.845 / 41.682 | 47.011 / 39.652 |
| feed.seconds-completion | 48.996 / 70.508 | 49.937 / 69.718 | 62.268 / 38.006 |
| retail.new_viewers-returning_viewers | 70.679 / 51.187 | 72.176 / 49.471 | 73.694 / 44.833 |
| news.speed-depth | 45.604 / 47.147 | 45.769 / 47.143 | 46.036 / 46.965 |
| delivery.dispatch-transit | 52.281 / 86.922 | 54.363 / 85.285 | 58.968 / 77.228 |

### Both objectives at equal priority

Active groups have at least one positive gain for that objective. A group may be active for just one objective. Each score pair below uses the same ordering for both objectives.

| Pair | Active left / right | Shared | Plain | Ranked | Guided |
|---|---:|---:|---:|---:|---:|
| web.relevance-dwell | 1,843 / 1,844 | 31.323 / 50.903 | 31.481 / 51.239 | 31.951 / 50.721 | 31.358 / 51.315 |
| web.relevance-query_clicks | 1,843 / 992 | 43.055 / 41.040 | 43.750 / 40.242 | 43.720 / 40.420 | 44.163 / 40.231 |
| web.relevance-url_clicks | 1,843 / 1,845 | 30.355 / 54.696 | 30.678 / 54.614 | 30.678 / 54.614 | 30.678 / 54.614 |
| web.query_clicks-dwell | 992 / 1,844 | 34.750 / 48.026 | 34.966 / 50.413 | 34.966 / 50.413 | 35.042 / 50.439 |
| gallery.click-long_view | 8,136 / 3,803 | 44.957 / 42.138 | 45.754 / 41.421 | 45.551 / 41.968 | 45.845 / 41.682 |
| gallery.click-completion | 8,136 / 2,188 | 46.006 / 60.302 | 45.887 / 59.927 | 45.887 / 59.927 | 45.924 / 60.528 |
| gallery.click-seconds | 8,136 / 7,940 | 46.988 / 42.657 | 46.548 / 42.393 | 47.236 / 42.737 | 47.158 / 42.694 |
| gallery.completion-seconds | 2,188 / 7,940 | 60.825 / 41.249 | 59.452 / 41.398 | 59.887 / 41.392 | 60.378 / 41.361 |
| feed.long_view-completion | 15,541 / 12,486 | 57.354 / 69.657 | 57.276 / 69.903 | 57.276 / 69.903 | 57.262 / 69.895 |
| feed.long_view-like | 15,541 / 1,088 | 49.545 / 48.830 | 49.500 / 49.344 | 49.289 / 49.509 | 49.289 / 49.509 |
| feed.seconds-completion | 19,998 / 12,486 | 49.916 / 69.657 | 50.305 / 69.303 | 50.305 / 69.303 | 49.937 / 69.718 |
| feed.seconds-like | 19,998 / 1,088 | 55.151 / 48.537 | 54.091 / 49.161 | 54.091 / 49.161 | 54.379 / 49.190 |
| retail.reach-carts | 3,584 / 1,955 | 72.110 / 50.354 | 72.620 / 49.874 | 73.660 / 49.309 | 73.660 / 49.309 |
| retail.reach-buyers | 3,584 / 900 | 73.012 / 50.374 | 72.911 / 50.322 | 73.658 / 48.626 | 73.618 / 48.725 |
| retail.carts-returning_viewers | 1,955 / 2,799 | 51.379 / 49.663 | 51.428 / 49.867 | 51.708 / 49.739 | 51.708 / 49.739 |
| retail.new_viewers-returning_viewers | 3,584 / 2,799 | 72.588 / 48.796 | 72.069 / 49.687 | 72.176 / 49.471 | 72.176 / 49.471 |
| news.points-breadth | 4,091 / 3,346 | 48.296 / 45.776 | 48.287 / 45.430 | 48.287 / 45.430 | 48.287 / 45.430 |
| news.points-speed | 4,091 / 3,346 | 47.265 / 45.836 | 46.985 / 45.801 | 46.985 / 45.801 | 47.081 / 45.895 |
| news.points-depth | 4,091 / 3,577 | 48.227 / 47.173 | 48.311 / 46.998 | 48.335 / 47.412 | 48.335 / 47.412 |
| news.speed-depth | 3,346 / 3,577 | 45.679 / 46.913 | 45.878 / 47.167 | 45.769 / 47.143 | 45.769 / 47.143 |
| delivery.dispatch-poor_review | 1,450 / 812 | 55.441 / 36.279 | 54.716 / 36.322 | 55.656 / 36.014 | 55.882 / 36.118 |
| delivery.wait-poor_review | 1,450 / 812 | 82.170 / 32.439 | 81.706 / 32.983 | 81.789 / 32.968 | 81.789 / 32.968 |
| delivery.dispatch-transit | 1,450 / 1,450 | 54.197 / 85.578 | 54.363 / 85.285 | 54.363 / 85.285 | 54.363 / 85.285 |
| delivery.late-dispatch | 449 / 1,450 | 26.478 / 53.723 | 33.704 / 51.303 | 32.273 / 52.147 | 32.273 / 52.147 |

## How often did a memory proposal win?

For each policy, 24 problems × 3 draws × 3 scored priorities give 216 decisions. A decision fixes the model and output mix. A memory policy can change the winning model simply by removing a competitor. The table attributes observed score differences to the final choices. It cannot tell us what any single mechanism would achieve in isolation.

| Policy | Same choice as Plain | Model absent from Plain’s six | Contribution | Different choice on model available to Plain | Contribution |
|---|---:|---:|---:|---:|---:|
| Ranked | 165 | 29 | -0.0106 | 22 | +0.0319 |
| Guided | 131 | 56 | +0.0266 | 29 | +0.0256 |

Contributions sum the changes in a group and divide by all 216 decisions. The two contributions for a policy add to its mean difference from Plain, up to rounding. Ranked’s new models made a negative contribution. Its overall gain came from choosing differently among models already available to Plain.

## Variation by draw

| Scope and draw | Shared | Plain | Ranked | Guided | Δ Ranked | Δ Guided |
|---|---:|---:|---:|---:|---:|---:|
| Added 12 · 101 | 53.482 | 53.681 | 53.601 | 53.607 | -0.080 | -0.074 |
| Added 12 · 202 | 53.501 | 53.672 | 53.707 | 53.703 | +0.035 | +0.031 |
| Added 12 · 303 | 53.817 | 53.991 | 54.001 | 54.009 | +0.010 | +0.018 |
| All 24 · 101 | 51.512 | 51.588 | 51.615 | 51.666 | +0.026 | +0.078 |
| All 24 · 202 | 51.579 | 51.704 | 51.737 | 51.775 | +0.034 | +0.072 |
| All 24 · 303 | 51.714 | 51.817 | 51.821 | 51.825 | +0.004 | +0.007 |

The approximate intervals account for 1,880 search queries, 978 distinct users across both video interfaces, and 28 retail, 29 news and 56 delivery dates. The intervals condition on these trained models, draws and sources. They omit training variability, dependence between dates, repeated URLs across queries and choice of datasets. Tasks within a source share observations. Interpret the differences as results on these specific data.

## Audit trail

The [protocol](../PROTOCOL.md) and expanded training code were recorded in `8acebac`. A failed training conflict check led to one [documented substitution](../PROTOCOL.md#additional-tasks) in `b020fb1`. The 72 validation records for the final problem list were committed in `eb6e63a` before test fitting. The validation SHA-256 commitment is `285ed82ee3ed9f80c1c5807379973a458b8b833dc6ef474fe447760da243387a`. The first 36 validation and test records each match the previous 12-problem run exactly.

The final catalog required 641 validation fits and 307 held-out refits after sharing identical jobs. The saved trial table contains the union across policies. Each policy could select only the shared incumbent or one of its own six proposals. Replay checks the choices and recomputes scores and intervals from the aggregate records. To verify fit outputs and cluster contributions from raw data, use the [reproduction instructions](../README.md#reproduce-from-source).

```bash
python -m benchmark.tradeoffs replay
python -m benchmark.tradeoffs replay --task retail.new_viewers-returning_viewers
python -m benchmark.tradeoffs replay --task news.speed-depth
python -m benchmark.tradeoffs replay --task delivery.dispatch-transit
```

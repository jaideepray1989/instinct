# How much did memory help?

**Memory helped a little in this run.** Ranked gained 0.054 NDCG points over equal-budget search, and Guided gained 0.113. Both lost slightly on the third draw. The advantage on future searches remains uncertain.

[How to run the suite](../README.md) · [Protocol](../PROTOCOL.md) · [Decisions](locks.jsonl) · [Held-out scores](scores.jsonl) · [Cluster statistics](audit.jsonl)

| Policy | Search budget after the incumbent | Mean points | Difference from Plain | Conditional 95% interval | Wins / ties / losses vs Plain |
|---|---|---:|---:|---:|---:|
| Shared | No additional models | 49.603 | −0.022 | [−0.092, +0.048] | 5 / 0 / 7 |
| Plain | Six distinct models sampled without memory | 49.625 | — | — | — |
| Ranked | Keep five proposals, consult memory for the sixth | 49.679 | +0.054 | [+0.025, +0.083] | 6 / 5 / 1 |
| Guided | Keep two proposals, consult memory for up to four | 49.738 | +0.113 | [+0.067, +0.158] | 9 / 1 / 2 |

The score equally weights the three interior priorities, three paired draws and 12 tasks. For each priority a single ordering must serve both goals. Results are offline ranking points on logged exposures. They cannot establish a change in live clicks, watch time or revenue.

![Ranked and Guided changes from the equally provisioned control, with all 12 tasks shown](tradeoffs.svg)

## Where memory mattered

The largest gain was on gallery **click versus watch seconds**. Removing this pair reduces the mean gain to **+0.013** for Ranked and **+0.082** for Guided. The single-edit result is particularly sensitive to this one task.

There were 108 scored decisions per arm across 12 tasks, three draws and three interior priorities. The table groups decisions by what was ultimately deployed. Contributions divide the sum of point differences in that group by all 108 decisions.

| Policy | Same lock as Plain | Selected model absent from Plain | Contribution | Different lock on an available model | Contribution |
|---|---:|---:|---:|---:|---:|
| Ranked | 89 | 6 | +0.0026 | 13 | +0.0516 |
| Guided | 61 | 30 | +0.0750 | 17 | +0.0378 |

**Example.** On click versus watch seconds in draw 101, Plain selected its sixth proposal, which normalizes item features by the variation within a list. Ranked substituted a different sixth proposal. Validation then retained the second proposal, which encodes the other items on the list. The substituted proposal never reached the test set. This explains how changing which candidates compete can help even when a memory proposal does not win.

For Guided, newly introduced models won 30 locks. Those decisions improved held-out utility 19 times and hurt it 11 times. Their net contribution was roughly two-thirds of Guided’s gain. This is an accounting of observed choices. It does not identify the causal value of each mechanism.

## Scores by objective pair

| Pair | Shared | Plain | Ranked | Guided | Δ Ranked | Δ Guided |
|---|---:|---:|---:|---:|---:|---:|
| web.relevance-dwell | 43.400 | 43.678 | 43.708 | 43.691 | +0.030 | +0.012 |
| web.relevance-query_clicks | 42.083 | 42.044 | 42.069 | 42.365 | +0.025 | +0.320 |
| web.relevance-url_clicks | 44.681 | 44.832 | 44.854 | 44.832 | +0.022 | +0.000 |
| web.query_clicks-dwell | 42.716 | 43.575 | 43.575 | 43.505 | +0.000 | -0.070 |
| gallery.click-long_view | 44.062 | 44.120 | 44.148 | 44.193 | +0.028 | +0.072 |
| gallery.click-completion | 53.191 | 52.827 | 52.827 | 53.155 | +0.000 | +0.328 |
| gallery.click-seconds | 44.793 | 44.470 | 44.982 | 44.926 | +0.511 | +0.456 |
| gallery.completion-seconds | 50.975 | 50.649 | 50.692 | 50.690 | +0.042 | +0.040 |
| feed.long_view-completion | 63.768 | 63.817 | 63.817 | 63.791 | +0.000 | -0.026 |
| feed.long_view-like | 50.884 | 50.994 | 50.986 | 51.165 | -0.008 | +0.171 |
| feed.seconds-completion | 61.131 | 61.136 | 61.136 | 61.149 | +0.000 | +0.014 |
| feed.seconds-like | 53.548 | 53.354 | 53.354 | 53.390 | +0.000 | +0.036 |
| Mean | 49.603 | 49.625 | 49.679 | 49.738 | +0.054 | +0.113 |

## Inspect both objectives

At equal priority, Guided earned **45.845 click and 41.682 long-view points** on the gallery, compared with Plain’s **45.754 and 41.421**. Both improved. On relevance versus dwell, Guided gave up 0.123 relevance points for 0.076 dwell points at equal priority. Its mean over all three priorities still improved by 0.012.

The next table holds the policy fixed at Guided. Each cell contains left / right held-out NDCG points at the stated priority for the left objective. The judge always uses validation choices, so occasional reversals on the test data are possible.

| Pair | 20% | 50% | 80% |
|---|---:|---:|---:|
| web.relevance-dwell | 28.006 / 53.438 | 31.358 / 51.315 | 44.067 / 30.654 |
| gallery.click-long_view | 44.878 / 42.874 | 45.845 / 41.682 | 47.011 / 39.652 |
| feed.seconds-completion | 48.996 / 70.508 | 49.937 / 69.718 | 62.268 / 38.006 |

For the complete equal-priority comparison, the sample column shows how many held-out groups have positive gain on each objective. A group with zero gain can still inform the other objective.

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

## How stable were the results?

| Draw | Shared | Plain | Ranked | Guided | Δ Ranked | Δ Guided |
|---|---:|---:|---:|---:|---:|---:|
| 101 | 49.541 | 49.495 | 49.628 | 49.725 | +0.132 | +0.229 |
| 202 | 49.656 | 49.735 | 49.767 | 49.848 | +0.032 | +0.113 |
| 303 | 49.610 | 49.644 | 49.642 | 49.640 | −0.002 | −0.004 |

Differences use full precision. The conditional intervals account for repeated measurements within 1,880 queries and 978 distinct video users, including the same users on both interfaces. They condition on the fitted models and these three draws. They do not include variability from new model initializations, new searches, repeated URLs across queries or different datasets. There are only two source datasets. The comparison supports conclusions about these fitted rankings on the sampled traffic.

## Audit trail

The [protocol](../PROTOCOL.md) and training code were recorded in `f7a185f`. The validation decisions were recorded in `270c3ee` before refitting. Their SHA-256 commitment is `e20e50da9e72401436d14270cee6a64822ca7e611bbf585c1ff9eece9986c756`. The full study ran 324 distinct validation fits and 156 distinct held-out refits after sharing identical jobs. The scripted reader used the [expanded KB](../../../examples/research_memory/mechanisms.md). No hosted LLM calls were used.

```bash
python -m benchmark.tradeoffs replay
python -m benchmark.tradeoffs replay --task web.relevance-dwell
python -m benchmark.tradeoffs replay --task gallery.click-long_view
```

The recorded trial table is a union for audit purposes. Each policy could select only its own six proposals or the shared incumbent. Replay validates the locks and recomputes the scores and intervals from aggregate records. Verifying the raw cluster contributions requires running the [full evaluation](../README.md#reproduce-from-source).

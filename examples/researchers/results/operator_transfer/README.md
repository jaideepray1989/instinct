# New tasks for the operator transfer check

**Matched Max scored significantly higher in the transfer study.** The [operator-based researcher](../../evidence_blocks/) scored 36.156 points against 43.854 for matched Astra Max. The paired difference was -7.698, with a 95% paired task bootstrap interval of [-16.962, -0.886]. The two-sided exact signed-rank p-value was 0.0488281. Median change was -0.609. The Bonferroni sensitivity across nine comparisons gave p = 0.439453.

This supplemental test has separate synthetic problems and incumbents. It cannot be pooled with the [official 14-task results](../early_ranked/README.md). The researcher revision was frozen at `edc6799` before task authors received the [interface](interface.txt). Two isolated model contexts authored seven tasks apiece, without access to the agent. A third provided 16 independent draft options per family. All tasks were retained. Every researcher decision used GPT-6.3 Astra with max reasoning as set by the operator.

## Paired results

| Group | Matched Max | Memory | Change | Wins / ties / losses |
| --- | ---: | ---: | ---: | ---: |
| ALL | 43.854 | 36.156 | -7.698 | 3 / 4 / 7 |
| DNN | 40.697 | 26.935 | -13.763 | 1 / 1 / 5 |
| GR | 47.012 | 45.378 | -1.634 | 2 / 3 / 2 |
| Draw 1 | 43.993 | 36.120 | -7.873 | 2 / 5 / 7 |
| Draw 2 | 42.623 | 34.378 | -8.244 | 1 / 7 / 6 |
| Draw 3 | 44.948 | 37.970 | -6.977 | 1 / 9 / 4 |

| Task | Matched Max | Memory | Change | Draw wins / ties / losses |
| --- | ---: | ---: | ---: | ---: |
| dnn.crew-audition | 55.081 | 1.015 | -54.066 | 0 / 0 / 3 |
| dnn.drift-correction | 57.295 | 50.680 | -6.615 | 0 / 0 / 3 |
| dnn.fare-filter | 15.020 | 17.800 | +2.780 | 1 / 1 / 1 |
| dnn.fleet-load | 44.675 | 43.458 | -1.218 | 0 / 2 / 1 |
| dnn.four-hour-storage | 35.706 | 0.000 | -35.706 | 0 / 0 / 3 |
| dnn.proof-match | 37.639 | 36.127 | -1.513 | 1 / 1 / 1 |
| dnn.studio-taste | 39.463 | 39.463 | +0.000 | 0 / 3 / 0 |
| gr.exchange-desk | 65.297 | 65.397 | +0.100 | 1 / 2 / 0 |
| gr.pantry-cycle | 75.961 | 75.961 | +0.000 | 0 / 3 / 0 |
| gr.price-watch | 40.470 | 32.750 | -7.720 | 0 / 0 / 3 |
| gr.resume-series | 25.080 | 25.080 | +0.000 | 0 / 3 / 0 |
| gr.size-carryover | 12.976 | 13.068 | +0.092 | 1 / 2 / 0 |
| gr.supply-pairs | 80.205 | 80.205 | +0.000 | 0 / 3 / 0 |
| gr.trial-conversion | 29.093 | 25.185 | -3.908 | 0 / 1 / 2 |

## Where the implementations differed

Each arm starts with the same two trained drafts. Matched Max can write its own challenger. The memory agent can use one reviewed mechanism retained alongside its source paper. Both get a standalone version and a residual version. An independent check rejects unrelated proposals. An anonymous reviewer can replace the backup in experiments four and six if the challenger has a clear advantage. If experiment four uses a challenger that fails to improve both seeds versus the previous leader, the other version cannot run. Both researchers keep the official validation winner.

| Stage | Matched Max | Memory |
| --- | ---: | ---: |
| Runs with eligible challenger | 42 | 18 |
| Slots used by challengers | 62 | 9 |
| Challenger won validation | 21 | 0 |
| Any selected model confirmed | 41 | 35 |
| Severe losses | 0 | 0 |

The memory agent could implement a retained mechanism in 22 of 42 runs, down from 39 on the [development openings](../evidence_blocks/README.md). Four of those 22 abstained at adaptation. The three available mechanisms were the cross matrix (14), additive visit pointer (6) and repeat scatter (2). All eight memory proposals trained at edit four failed to beat the prior leader on at least one validation seed. Matched Max used 39 independent challengers at edit four and retired 16. The arms selected different programs in 21 runs. This measures two full workflows. It does not isolate the effect of retrieval from the programming freedom afforded by the control.

## What drove the gap?

**Crew Audition** and **Four Hour Storage** account for 83% of the net difference. These two tasks lost in all three draws. All three task-averaged improvements in favor of memory came from independent drafts or the incumbent. None of the nine trained memory challengers won validation. As a result, this evaluation does not measure the private score those discarded challengers would have achieved.

- In Crew Audition (−54.066 points), a crew needs both skills in either of two specialties. Max grouped the two pairs and used a shared scorer before pooling across specialties. The memory arm had no implementation available in two draws. In the remaining draw a generic matrix cross had to learn which fields formed each pair.
- In Four Hour Storage (−35.706), the charge at each hour depends on previous surpluses and deficits. Max used a cumulative sum of the hourly imbalance and learned from the peak, range and final charge. Its residual variant won all three draws. The memory agent could try only a cross matrix. It kept the incumbent each time.
- In Price Watch (−7.720), Max compared earlier and later prices of the same listing. The one eligible pointer record addressed copying from positions. It did not encode a price change across repeated observations of a listing. The agent declined it.

The practical issue is the loss of a task-specific implementation slot. The same independently written challenger should remain available when memory has no suitable implementation. A new comparison would need to match the number of candidate proposals and blind reviews. This recommendation is a hypothesis.

### Follow-up implementation check

The [optional independent fallback](../../../../docs/ranked-memory.md#keep-an-independent-challenger-available) was added after scoring. We replayed the 42 opening packets, with the same independent author and review responses from the control arm. In all 24 openings with an empty bank the fallback reproduced the independent fourth-edit review request, including program text, observations, anonymous labels, lead and backup. The other 18 candidate sets were untouched. See [the routing log](fallback-check.csv). A [full trajectory replay and public validation diagnostic](FOLLOWUP.md) followed this initial check. The original study tables and tests remain unchanged.

## Evaluation and audit

The [protocol](PLAN.md) fixes the contrast, budgets and analysis. Each fit uses 2,048 training and 1,024 validation requests. Each draw has two independent test panels of 4,096 examples apiece and three refits per panel. All 84 finalists were locked before private scoring. The score is 100 times the smaller of the two headroom fractions, with −100 for a severe regression. Higher is better. The observations are 14 paired task differences averaged over three draws per task. Related tasks, shared authors and model weights limit the assumptions of independent symmetric differences. Draw and family results are descriptive.

Each workflow used all six slots. Of 504 attempts, 497 were eligible. A GRU exceeded the time budget in three Max and four memory slots. Its attempts could not win. An adapter bug was corrected before fourth-edit training. All earlier decisions were preserved. See [implementation notes](CORRECTION.md). The complete replay archive contains the new task generators, original requests, source checks, votes, timing records, panel receipts and commitments.

From the project root, use Python's standard library to verify the refit scores, paired changes, coverage and exact test.

```bash
python examples/researchers/results/operator_transfer/summarize.py
```

[Primary test](primary.csv) · [Families](families.csv) · [Draws](draws.csv) · [Tasks](tasks.csv) · [Pairs](paired.csv) · [Experiments](experiments.csv) · [Admitted mechanisms](mechanisms.csv) · [Selection counts](selection.csv) · [Refits](panels.csv)

# Comparing two knowledge bases with the same ranked architecture templates

Astra Max (gpt-6.3-astra, max reasoning) ran the 14 DNN and GR Hard Discovery tasks in Instinct. Every researcher had six experiments and three independent draws per task. Scores are Instinct points, higher is better. Task averages count equally. Both W/T/L columns count task wins, ties and losses for the 700-record policy.

| Family | Matched Max (N) | Ranked (M) | 700 + templates (R) | R − N | R − M | W/T/L vs N | W/T/L vs M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DNN | 6.172 | 6.094 | 6.451 | +0.279 | +0.356 | 3/2/2 | 1/5/1 |
| GR | 3.290 | 4.057 | 3.795 | +0.505 | -0.263 | 4/1/2 | 0/6/1 |
| All 14 | 4.731 | 5.076 | 5.123 | +0.392 | +0.047 | 7/3/4 | 1/11/2 |

Against equally provisioned Max, the mean change was +0.392 points (95% bootstrap interval -0.284 to +1.104, two-sided signed-rank p = 0.4131, Holm-adjusted p = 0.8262). Against current ranked memory, the mean change was +0.047 points (95% bootstrap interval -0.394 to +0.576, two-sided signed-rank p = 1, Holm-adjusted p = 1).

## What changed

- N uses the public task, the researcher's own plans and training inputs to design a new trainable operator. There is no supplied memory.
- M uses the [existing ranked policy](../../../../docs/ranked-memory.md) with its 64-paper snapshot and approved implementation menu.
- R uses only the [700-record index](../../../research_memory/mechanisms.md) for supporting evidence. The [template adapter](../../template_memory.py) asks about the same operator families as M, with both plan summaries. After reflection it requires a retained source, a specific supported computation, local differences, an explicit plan gap and an observed input statistic. It can abstain. A separate reviewer checks task, plan and mechanism fit against the actual compiled code.

The [prior study](../mechanism_memory/README.md) let R write new operators. Here M and R share the exact same [reviewed implementations](../../ranked_blocks/). Every task has a single available block, in direct and residual forms. We verified the program text against the registry before scoring. Proposals, validation histories and private panels are fresh. Differences between the two studies cannot be attributed to templates alone.

## Where the policies diverged

R recalled 40 distinct records, retained 18 and used 6 to justify local template adaptations. The agent submitted a transfer in 40 of 42 searches. The [mechanism trace](mechanisms.csv) separates source-supported operators from the investigator’s hypothesis.

| Policy | Eligible searches | Replaced sixth | Won validation | Transferred | Confirmed winners | All confirmed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched Max | 42 | 26 | 9 | 7 | 0 | 6 |
| Current ranked | 40 | 37 | 14 | 11 | 3 | 5 |
| 700 + templates | 40 | 36 | 14 | 11 | 2 | 5 |

Eligible searches have at least one approved challenger. The next four columns count trained challengers, their validation wins, winners improving both private panels without severe regression, and winners meeting the confirmation rule. The last column counts all confirmed finalists including those from the first five edits. See [full counts by architecture](funnel.csv).

The two memory workflows presented the same choices in 36/42 searches, provided identical reviewer inputs in 0/42, ran the same sixth program in 32/42, and selected the same finalist in 39/42. When the available choices agree, the only input difference the reviewer can see is the descriptive training observation. Independent reviewers can also disagree. This limits causal claims about retrieval quality. See the [per-draw checks](menus.csv).

## Interpretation

The 700-record policy had the highest mean score, but neither comparison was statistically significant. It beat current ranked memory on one task, tied on 11 and lost on two. With only three nonzero task differences, even unanimous signs would give an exact two-sided signed-rank p of at least 0.25.

All three changed finalists came from identical program menus. On DNN distinctiveness in draw two, the 700-record policy selected the direct template, scoring 1.685 points versus −6.682 for the earlier edit retained by current ranked memory. Across draws this gave a 2.789-point advantage on the task. Removing that task changes the overall difference from +0.047 to −0.164.

On DNN catalog-center in draw two, the residual template scored 0.166 versus 1.055 for the direct version. On GR intent-blend in draw one, the 700-record policy chose the backup, leaving edit four as its finalist at 10.395 points. Current ranked memory’s pointer model won validation and scored 15.908. No change in candidate availability changed a finalist.

Only six distinct records supported the 40 template proposals. Twenty of the 21 GR transfers used the operation that adds attention weights for occurrences of the same item. This registry offers little scope for the larger library to produce additional programs. Both memory workflows had 14 challenger validation wins and 11 challenger wins that improved both private panels. These data do not establish a performance reason to change the default policy.

## Paired draws

| Draw | Matched Max | Ranked | 700 + templates | R − N | R − M |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 4.714 | 4.760 | 4.366 | -0.348 | -0.394 |
| 2 | 3.982 | 4.170 | 4.705 | +0.723 | +0.534 |
| 3 | 5.498 | 6.298 | 6.298 | +0.800 | 0.000 |

## Per-task averages

| Task | Matched Max | Ranked | 700 + templates | R − N | R − M |
| --- | ---: | ---: | ---: | ---: | ---: |
| DNN · catalog-center | -0.355 | 0.170 | -0.127 | +0.228 | -0.296 |
| DNN · compatibility | 17.298 | 17.089 | 17.089 | -0.209 | 0.000 |
| DNN · distinctiveness | -2.217 | -3.239 | -0.450 | +1.767 | +2.789 |
| DNN · scarcity | 1.998 | -0.288 | -0.288 | -2.286 | 0.000 |
| DNN · specialist | 6.985 | 6.985 | 6.985 | 0.000 | 0.000 |
| DNN · substitutes | 15.277 | 15.277 | 15.277 | 0.000 | 0.000 |
| DNN · veto | 4.216 | 6.667 | 6.667 | +2.451 | 0.000 |
| GR · comeback | 3.140 | 3.140 | 3.140 | 0.000 | 0.000 |
| GR · coupled-signals | 1.968 | 2.071 | 2.071 | +0.103 | 0.000 |
| GR · follow-through | 2.333 | 1.493 | 1.493 | -0.840 | 0.000 |
| GR · intent-blend | 10.333 | 15.373 | 13.535 | +3.202 | -1.838 |
| GR · organic-click | 0.054 | 1.232 | 1.232 | +1.178 | 0.000 |
| GR · price-fit | 4.096 | 3.834 | 3.834 | -0.261 | 0.000 |
| GR · return-window | 1.106 | 1.259 | 1.259 | +0.153 | 0.000 |

## Design and uncertainty

Each draw generated three pairs of plans, observing public validation results after the first and second pairs. Policies shared the first five programs and the untested backup. Each could propose one additional block in direct and residual forms. After the fourth trial a blind reviewer compared eligible challengers to the backup for slot six. The fifth proposal was fixed. The review preceded both remaining experiments. Only exact duplicate fits were reused.

Each of 126 research trajectories had two supplied baselines and six budgeted edits. All finalists were selected by public validation and locked before scoring. Each draw used two disjoint private panels with three refits per panel. The [scorer](../../../../benchmark/autoresearch/challenge.py) uses the worse panel's normalized gain over the incumbent, scaled by 100, with a −100 penalty for severe regression. Confirmation requires threshold gains and a majority of refit wins on each panel.

Inference uses 14 task means over the three paired draws. Exact two-sided Wilcoxon signed ranks use midranks and omit zero differences. Holm correction covers the two primary comparisons at 5%. The four architecture comparisons form a separate exploratory family. Percentile intervals use 100,000 paired task resamples. These intervals describe means and can differ from adjusted rank tests. The benchmark tasks are familiar, synthetic, and related within family. With seven tasks the smallest attainable two-sided p is 0.015625, so none of the four architecture tests can clear the first Holm threshold of 0.0125. Treat those results as descriptive. The model readers and reviewers ran in separate contexts of the same model family.

## Verify the tables

Run the standard-library check from the repository root.

```bash
python examples/researchers/results/template_memory/summarize.py
```

The check verifies the [756 experiments](experiments.csv), common first five programs, [finalists](validation.csv), record use, [42 paired observations](paired.csv) and [group means](families.csv). It requires no model calls. Additional tables cover [task means](tasks.csv), [draws](draws.csv), [proposal diversity](diversity.csv), [paired tests](tests.csv), [sensitivity](sensitivity.csv) and the [comparison between controls](controls.csv). The separate study archive contains the prompts, model responses, source programs, measurement receipts and full offline replay.

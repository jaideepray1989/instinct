# Can a mechanism library improve architecture search?

Astra Max (gpt-6.3-astra, max reasoning) ran the 14 DNN and GR Hard Discovery tasks in Instinct. Every researcher had six experiments and three independent draws per task. Scores are Instinct points, higher is better. Task averages count equally. Both W/T/L columns count task wins, ties and losses for mechanism memory.

| Family | Matched Max (N) | Ranked (M) | Mechanisms (R) | R − N | R − M | W/T/L vs N | W/T/L vs M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DNN | 8.540 | 8.901 | 8.757 | +0.217 | -0.145 | 2/2/3 | 1/4/2 |
| GR | 3.937 | 4.726 | 3.920 | -0.016 | -0.806 | 1/4/2 | 1/3/3 |
| All 14 | 6.238 | 6.814 | 6.339 | +0.100 | -0.475 | 3/6/5 | 2/7/5 |

Against equally provisioned Max, the mean change was +0.100 points (95% bootstrap interval -0.424 to +0.717, two-sided signed-rank p = 0.9453, Holm-adjusted p = 0.9453). Against current ranked memory, the mean change was -0.475 points (95% bootstrap interval -1.355 to +0.079, two-sided signed-rank p = 0.2969, Holm-adjusted p = 0.5938).

## What changed

- N uses the public task, the researcher's own plans and training inputs to design a new trainable operator. There is no supplied memory.
- M uses the [existing ranked policy](../../../../docs/ranked-memory.md) with its 64-paper snapshot and approved implementation menu.
- R uses the [700 mechanism records](../../../research_memory/mechanisms.md). The researcher asks about both opening plans, reflects on the recalled evidence and implements a retained mechanism. A different reviewer checks relevance to the task, both plans and the cited operator. The memory exposes only recall and reflection.

Across the three draws, the 84 challenger slots per policy contained 28 distinct program texts for current ranked memory, 84 for matched Max and 84 for mechanism memory. Distinct code can express similar ideas. The comparison with M includes both new evidence and the move to agent-authored code. N shares this code-writing opportunity with R. Proposal slots and training budgets match. Model calls and tokens can differ. The indices and all diagnostic answers were frozen before the benchmark. The [independent test](../../../research_memory/mechanism_checks/README.md) checked 144 source-informed questions, including 20 unsupported requests. Reader precision was 97.8%, recall 100% and strict reflection 94.4%. The reader could inspect a full family directory. Reflection received reference evidence and distractors independently of the recall output.

## Which ideas reached the final model?

Across 42 paired searches R recalled 49 distinct records, retained 23 in reflection and implemented 20. Its 42 proposals include 30 paper mechanisms and 12 explicitly labeled adaptations. At least one attachment remained eligible in 42 searches. The [source and decision history](mechanisms.csv) links each proposed change to its record, risk, control and final result. Unused challengers have no measured counterfactual score.

| Researcher | Replaced edit six | Replacement won validation | Confirmed finalists | Severe regressions |
| --- | ---: | ---: | ---: | ---: |
| Matched Max | 31 | 9 | 7 | 0 |
| Current ranked | 41 | 15 | 7 | 0 |
| Mechanism memory | 12 | 1 | 7 | 0 |

Confirmation applies to the final model, which can come from any edit or the incumbent. A replacement won validation only when edit six changed and became the finalist.

## What the decisions show

Current ranked memory led on both architectures and all three draws. Neither primary comparison established an improvement for mechanism memory. The biggest gap appeared before private evaluation. Of 42 proposed challengers, the ranker chose 12 for training and just one became the finalist. Current ranked memory produced 15 such finalists and matched Max produced nine.

GR accounted for most of the shortfall. Reviewers chose a mechanism-backed challenger in 2 of 21 GR searches and 10 of 21 DNN searches. On GR intent-blend, the current policy’s direct pointer model won validation in all three draws. Mechanism memory retained the backup and selected an earlier edit each time. The average gap was 5.607 points on this task. Omitting it reduces the overall deficit to 0.080 points.

On DNN scarcity in draw one, the sole mechanism-backed finalist pooled learned comparisons with rival items. It improved NDCG@10 over the incumbent by 0.000181 on validation, 0.006110 on panel one and 0.000794 on panel two. It missed the confirmation threshold and scored 0.561 points. Current ranked memory scored 0.837 and matched Max scored 4.671 in the same draw.

The small overall lead over matched Max is sensitive to DNN veto. In draw two, Max selected a replacement that scored −3.032 points. Both memory workflows kept edit two, which scored 6.361. Omitting veto changes the overall difference versus Max from +0.100 to −0.133. These omissions are descriptive checks. The primary results include every task.

## Paired draws

| Draw | Matched Max | Ranked | Mechanisms | R − N | R − M |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 5.944 | 6.353 | 5.711 | -0.232 | -0.642 |
| 2 | 5.257 | 6.337 | 5.760 | +0.503 | -0.577 |
| 3 | 7.514 | 7.751 | 7.544 | +0.030 | -0.206 |

## Per-task averages

| Task | Matched Max | Ranked | Mechanisms | R − N | R − M |
| --- | ---: | ---: | ---: | ---: | ---: |
| DNN · catalog-center | -0.319 | -0.890 | -0.828 | -0.510 | +0.062 |
| DNN · compatibility | 29.164 | 29.164 | 29.164 | 0.000 | 0.000 |
| DNN · distinctiveness | 3.841 | 4.138 | 3.374 | -0.467 | -0.764 |
| DNN · scarcity | 2.056 | 0.497 | 0.187 | -1.869 | -0.310 |
| DNN · specialist | 10.147 | 10.147 | 10.147 | 0.000 | 0.000 |
| DNN · substitutes | 8.529 | 9.759 | 9.759 | +1.230 | 0.000 |
| DNN · veto | 6.363 | 9.494 | 9.494 | +3.131 | 0.000 |
| GR · comeback | 5.655 | 5.162 | 5.162 | -0.493 | 0.000 |
| GR · coupled-signals | 2.433 | 2.433 | 2.433 | 0.000 | 0.000 |
| GR · follow-through | 2.630 | 2.738 | 2.023 | -0.607 | -0.714 |
| GR · intent-blend | 9.827 | 15.434 | 9.827 | 0.000 | -5.607 |
| GR · organic-click | 0.879 | 2.140 | 1.864 | +0.985 | -0.276 |
| GR · price-fit | 4.391 | 4.391 | 4.391 | 0.000 | 0.000 |
| GR · return-window | 1.742 | 0.786 | 1.742 | 0.000 | +0.956 |

## Design and uncertainty

Each draw generated three pairs of plans, observing public validation results after the first and second pairs. Policies shared the first five programs and the untested backup. Each could propose one additional block in direct and residual forms. After the fourth trial a blind reviewer compared eligible challengers to the backup for slot six. The fifth proposal was fixed. The review preceded both remaining experiments. Only exact duplicate fits were reused.

Each of 126 research trajectories had two supplied baselines and six budgeted edits. All finalists were selected by public validation and locked before scoring. Each draw used two disjoint private panels with three refits per panel. The [scorer](../../../../benchmark/autoresearch/challenge.py) uses the worse panel's normalized gain over the incumbent, scaled by 100, with a −100 penalty for severe regression. Confirmation requires threshold gains and a majority of refit wins on each panel.

Inference uses 14 task means over the three paired draws. Exact two-sided Wilcoxon signed ranks use midranks and omit zero differences. Holm correction covers the two primary comparisons at 5%. The four architecture comparisons form a separate exploratory family. Percentile intervals use 100,000 paired task resamples. These intervals describe means and can differ from adjusted rank tests. The benchmark tasks are familiar, synthetic, and related within family. With seven tasks the smallest attainable two-sided p is 0.015625, so none of the four architecture tests can clear the first Holm threshold of 0.0125. Treat those results as descriptive. The model readers and reviewers ran in separate contexts of the same model family.

## Verify the tables

Run the standard-library check from the repository root.

```bash
python examples/researchers/results/mechanism_memory/summarize.py
```

The check verifies the [756 experiments](experiments.csv), common first five programs, [finalists](validation.csv), record use, [42 paired observations](paired.csv) and [group means](families.csv). It requires no model calls. Additional tables cover [task means](tasks.csv), [draws](draws.csv), [proposal diversity](diversity.csv), [paired tests](tests.csv), [sensitivity](sensitivity.csv) and the [comparison between controls](controls.csv). The separate study archive contains the prompts, model responses, source programs, measurement receipts and full offline replay.

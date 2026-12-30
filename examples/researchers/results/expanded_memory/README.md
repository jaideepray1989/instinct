# Does a larger literature library improve ranked memory?

We added [58 papers and 20 engineering posts](../../../research_memory/literature.md) to the original 64 papers. The only configuration change between the two memory arms was the literature supplement. The architecture library, validation rule, memory API and search procedure stayed fixed. See [how to use the expanded library](../../../research_memory/README.md#use-the-expanded-literature).

## Results

Each task contributes its mean over three matched Astra Max draws. Higher Instinct points are better. N is the equally provisioned no-memory control. M is the original ranked policy. R is the same policy with additional research notes. The final column counts wins, ties and losses on task averages.

| Architecture | Matched Max (N) | Original (M) | Expanded (R) | R − N | R − M | W/T/L vs M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DNN | 8.777 | 8.735 | 8.664 | -0.113 | -0.071 | 0/5/2 |
| GR | 3.395 | 3.659 | 3.758 | +0.363 | +0.099 | 2/5/0 |
| Sets | 8.040 | 8.191 | 8.191 | +0.151 | 0.000 | 0/7/0 |
| SLM | 7.906 | 17.143 | 16.116 | +8.210 | -1.027 | 0/4/3 |
| Tabular | 37.752 | 42.015 | 43.260 | +5.508 | +1.245 | 1/4/2 |
| DNN and GR | 6.086 | 6.197 | 6.211 | +0.125 | +0.014 | 2/10/2 |
| All tasks | 13.174 | 15.949 | 15.998 | +2.824 | +0.049 | 3/25/7 |

Against the original KB, expanded memory does not meet the corrected threshold for improvement. The paired mean change was +0.049 points (95% bootstrap interval -0.446 to 0.720, Holm p = 0.3223).

Against matched Max, expanded memory does not meet the corrected threshold for improvement. The paired mean change was +2.824 points (95% bootstrap interval 0.307 to 6.317, Holm p = 0.08981).

The changes against the original KB were −0.488, +0.752 and −0.116 points across draws. One tabular task, `normalized-load`, gained 9.239 points on average. Leaving it out gives −0.221 points across the other 34 tasks. The original KB confirmed 58 of 105 improvements against the supplied incumbent, compared with 57 for the expanded KB and 54 for matched Max. The intervals estimate mean differences and the corrected tests use signed ranks, so their thresholds can disagree.

## What reached the experiment

All 12 changed finalists occurred in runs without a retained new citation. In the 16 runs that kept an addition, the validation winner and its measured score were identical across both libraries. These observations do not support crediting the added papers or posts with the aggregate difference.

New material appeared in 72 of the 105 expanded retrievals. Reflection kept at least one addition in 16 runs. Of 78 additions, 32 were recalled at least once. The final citations included 10 distinct added papers and 0 distinct posts.

| Retained evidence | Runs | Different code menus | Different sixth experiments | Different validation winners |
| --- | ---: | ---: | ---: | ---: |
| At least one addition | 16 | 3 | 2 | 0 |
| Original records only | 89 | 6 | 14 | 12 |
| All runs | 105 | 9 | 16 | 12 |

Before adaptation, the eligible branch list differed in 2 of 105 runs. Both differences involved the tabular relative-order task. The DNN and GR lists were unchanged in every draw. Both arms generated 216 variants before relevance screening. Only 8 of 105 runs had different generated code sets. All were in sets, SLM or tabular.

The plan-aware question asks about a fixed pair of mechanisms. New notes can suggest implementation details, risks or controls. Only a reviewed paper with a matching implementation can authorize a candidate. A separate relevance screen precedes anonymous ranking. The reviewer sees code and training observations without source names. Independent sampling can change a decision even with the same menu. These post-selection counts cannot attribute score changes to specific citations.

## Design and scope

The study uses 35 familiar Hard Discovery tasks across five families. The three researcher trajectories for each task and the matched no-memory alternatives and votes were reused from the earlier comparison. Both memory arms received fresh Astra Max retrieval, reflection, adaptation, relevance screening and blind ranking. Both use the standard ranked policy. The transfer policy and its validation override are excluded. Each draw has 37 proposal slots and up to 74 composed variants across all tasks. Proposal opportunities and validation budgets match. Token costs can differ.

All 315 sessions completed six experiments, for 1,890 budgeted edits. Exact duplicates share fits. The first five experiments are paired, and only the sixth draft can change. Selection uses public validation. All sessions were locked before testing on two new panels of three refits per draw. Instinct points use the smaller normalized improvement on the two panels times 100, with a penalty of −100 for severe regression.

The two primary comparisons use exact two-sided Wilcoxon signed-rank tests on 35 task means with midranks, zeros omitted, and Holm correction. The 95% intervals resample paired task means 100,000 times. Ten exploratory family comparisons use a separate Holm correction. DNN and GR combined are descriptive. Related tasks and prior attention to these families limit generalization.

## Verify the tables

Run `python examples/researchers/results/expanded_memory/summarize.py` from the repository root. It checks the three draws per task, scores, deltas and task outcomes against the [family summary](families.csv). No ML dependencies are needed.

Inspect [all tasks](tasks.csv), [paired draws](paired.csv), [source use](sources.csv), [decision changes](routing.csv), [validation and panel deltas](validation.csv), [statistical tests](tests.csv), [sensitivity](sensitivity.csv) and the [control comparison](controls.csv).

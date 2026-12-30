# Ranked memory over an expanded architecture library

We compared six policies on seven DNN and seven GR Hard Discovery tasks. Each score averages three paired draws per task. Higher is better. The full library earned **6.081** points, a difference of **+0.111** from current ranked. Its 95% paired interval ran from 0.000 to 0.271. The Holm-adjusted p-value was 0.750.

| Policy | All 14 | DNN | GR | Confirmed / 42 |
| --- | ---: | ---: | ---: | ---: |
| N · Matched Astra Max | 5.273 | 8.019 | 2.528 | 8 |
| M · Current ranked | 5.970 | 8.363 | 3.577 | 8 |
| R · 700 only | 5.853 | 8.433 | 3.274 | 8 |
| E · More literature | 5.950 | 8.322 | 3.577 | 8 |
| X · Full library | 6.081 | 8.485 | 3.677 | 8 |
| C · Full + block choice | 6.061 | 8.509 | 3.613 | 8 |

[Run a public example](../../../../docs/ranked-memory.md#use-the-expanded-library-on-dnn-and-gr) · [Implementation](../../expanded_ranked.py) · [Earlier fixed-template study](../template_memory/README.md)

The [later paired replication](../replication/README.md) used fresh Astra Max decisions and test samples for the single comparison between the full library and matched Max. The two studies report separate results.

## What explains the difference?

The full library had the highest mean. No comparison passed the prespecified 5% Holm threshold. Against matched Max the raw p-value was 0.032, rising to 0.129 after adjustment. All six policies confirmed improvements on 8 of 42 runs.

Against current ranked, the full library gained on **DNN Distinctiveness (+0.801)**, **GR Return Window (+0.699)** and **DNN Catalog Center (+0.051)**. The other 11 task means tied. Catalog Center gained in one draw and lost in another. The mean gain across all tasks was zero in draw one, +0.255 in draw two and +0.077 in draw three.

All five changed finalists came from cases where both reviewers had the same program choices. On Return Window in draw two, current ranked kept its backup and edit three won validation. The full library chose the standalone pointer model. It won validation and gained 2.096 points on the private score. Different training observations or reviewer variation could explain the change. The two draws with a different menu both ended with identical finalists.

The larger directory increased context and left most programs unchanged. Keep the original ranked library as the default. Treat the full library as an opt-in experiment until more independent tasks show a reproducible advantage.

## What changed

- **N** gives Astra Max an independent challenger design slot with no supplied memory. Its review and training budgets match the ranked policies.
- **M** uses the original 66 notes on 64 papers and historical comparisons. **R** reads only the 700 mechanism records using the [template adapter](../../template_memory.py).
- **E** adds the 58 papers and 20 posts in the [literature supplement](../../../research_memory/data/literature.json) to M.
- **X** adds all [700 mechanisms](../../../research_memory/data/mechanisms.json) to E. Original sources, supplemental notes, mechanism records and prior comparisons compete for four evidence slots. The original approved paper must survive reflection to authorize code.
- **C** uses the X reflection and lets adaptation choose one reviewed implementation from the original, calibrated and transfer registries. Ten tasks have distinct alternatives. This changes the available implementations.

The evidence directory grows from 21,566 characters for M to 39,921 for E and 224,300 for X. These are directory lengths, excluding the query. The design matches experimental opportunities. It does not match token cost, latency or programming freedom.

## Paired differences

| Comparison | Mean Δ | DNN Δ | GR Δ | W / T / L | 95% interval | Exact p | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full library − Matched Astra Max | +0.808 | +0.466 | +1.149 | 9 / 3 / 2 | 0.135 to 1.788 | 0.032 | 0.129 |
| Full library − Current ranked | +0.111 | +0.122 | +0.100 | 3 / 11 / 0 | 0.000 to 0.271 | 0.250 | 0.750 |
| Full library − 700 only | +0.228 | +0.052 | +0.404 | 3 / 10 / 1 | -0.008 to 0.573 | 0.250 | 0.750 |
| Full library − More literature | +0.131 | +0.163 | +0.100 | 3 / 11 / 0 | 0.000 to 0.288 | 0.250 | 0.750 |
| More literature − Current ranked | -0.021 | -0.041 | 0.000 | 0 / 13 / 1 | -0.062 to 0.000 | 1.000 | 1.000 |
| Full + block choice − Full library | -0.020 | +0.024 | -0.065 | 3 / 8 / 3 | -0.152 to 0.114 | 0.844 | 1.000 |

Positive values favor the left policy. The first four comparisons form the primary test family. The final two are secondary. For each comparison we averaged three within-draw differences per task, then averaged the 14 task means. We count task wins, ties and losses before rounding. Intervals use 100,000 paired task bootstrap resamples. Exact two-sided Wilcoxon signed-rank tests discard zero differences and give equal absolute differences their average rank. We applied Holm correction within each test family. Treat the seven-task architecture splits as descriptive.

## Did different evidence change the code?

The full library retained at least one mechanism in 37 of 42 draws, covering 20 distinct records. The literature-only expansion retained a supplemental source in 8 draws. The full library retained one in 0. The count for C reuses X's recall and reflection.

| Contrast | Same before filter | Same code menu | Same sixth | Same finalist |
| --- | ---: | ---: | ---: | ---: |
| Full library − Matched Astra Max | 0 | 0 | 0 | 20 |
| Full library − Current ranked | 41 | 40 | 34 | 37 |
| Full library − 700 only | 40 | 38 | 34 | 38 |
| Full library − More literature | 42 | 42 | 35 | 37 |
| More literature − Current ranked | 41 | 40 | 38 | 41 |
| Full + block choice − Full library | 21 | 21 | 17 | 30 |

These counts are out of 42. Before filtering, we compare sets of compiled challenger sources. The code menu includes the original backup and all surviving alternatives, labeled for blind review. Two absent review menus count as equal. Training observations in a review can differ when code is identical. Independent reviewers can also disagree. Differences in final scores cannot by themselves identify which source helped.

## How often did the new idea transfer?

| Policy | Eligible | Replaced | Selected | Transferred | Confirmed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Matched Astra Max | 42 | 26 | 9 | 7 | 0 |
| Current ranked | 40 | 37 | 14 | 10 | 4 |
| 700 only | 40 | 36 | 14 | 10 | 3 |
| More literature | 42 | 37 | 13 | 9 | 4 |
| Full library | 42 | 42 | 17 | 13 | 4 |
| Full + block choice | 42 | 34 | 16 | 13 | 6 |

Each count is out of 42. Eligible means at least one challenger reached the pool. Replaced means the reviewer selected a challenger for the sixth edit. Selected means the challenger won the final validation comparison. Transferred requires a positive validation gain, positive gains on both private panels and no severe regression. Confirmed means a selected replacement also met the benchmark's minimum gains and majority-of-refits rule. The top table counts confirmed finalists from any edit.

C picked a non-default block in 21 draws. Its final program differed from X in 12. Read [decisions.csv](decisions.csv) for the citations, predictions, review reasons and outcomes, and [comparisons.csv](comparisons.csv) for program equality.

## Per-task means

| Task | N | M | R | E | X | C | X − M | X − N | C − X |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dnn.catalog-center | -0.934 | -0.315 | -0.150 | -0.604 | -0.264 | -0.150 | +0.051 | +0.670 | +0.114 |
| dnn.compatibility | 25.869 | 27.206 | 27.206 | 27.206 | 27.206 | 27.206 | 0.000 | +1.338 | 0.000 |
| dnn.distinctiveness | 2.925 | 1.374 | 1.700 | 1.374 | 2.175 | 1.700 | +0.801 | -0.750 | -0.475 |
| dnn.scarcity | 1.498 | 1.531 | 1.531 | 1.531 | 1.531 | 1.531 | 0.000 | +0.033 | 0.000 |
| dnn.specialist | 8.563 | 8.563 | 8.563 | 8.563 | 8.563 | 8.563 | 0.000 | 0.000 | 0.000 |
| dnn.substitutes | 17.118 | 17.118 | 17.118 | 17.118 | 17.118 | 17.650 | 0.000 | 0.000 | +0.532 |
| dnn.veto | 1.094 | 3.065 | 3.065 | 3.065 | 3.065 | 3.065 | 0.000 | +1.971 | 0.000 |
| gr.comeback | 2.085 | 2.085 | 2.085 | 2.085 | 2.085 | 2.085 | 0.000 | 0.000 | 0.000 |
| gr.coupled-signals | 0.591 | 1.047 | 1.047 | 1.047 | 1.047 | 1.047 | 0.000 | +0.456 | 0.000 |
| gr.follow-through | 2.408 | 2.764 | 2.764 | 2.764 | 2.764 | 2.408 | 0.000 | +0.357 | -0.357 |
| gr.intent-blend | 9.316 | 15.560 | 13.434 | 15.560 | 15.560 | 15.560 | 0.000 | +6.244 | 0.000 |
| gr.organic-click | -1.359 | -1.021 | -1.021 | -1.021 | -1.021 | -1.021 | 0.000 | +0.338 | 0.000 |
| gr.price-fit | 4.907 | 4.762 | 4.762 | 4.762 | 4.762 | 5.075 | 0.000 | -0.145 | +0.313 |
| gr.return-window | -0.251 | -0.154 | -0.154 | -0.154 | 0.545 | 0.136 | +0.699 | +0.796 | -0.409 |

## Design and limitations

Three independent Astra Max draws supplied the public research plans. We reused the frozen N, M and R decisions from the earlier study to preserve the pairing. Separate max-reasoning contexts produced the new E, X and C decisions. C shared the X evidence, then had separate adaptation, filtering and ranking. The roles saw only the public inputs relevant to their stage. No private result appeared in a researcher packet.

Plan-aware recall and reflection ran on both opening proposals. The agent adapted a supported operator to a specific gap, compiled a direct model and residual variant, then filtered for task, plan and mechanism fit. A blind reviewer saw the four available validation outcomes, the untrained fifth plan and the anonymized sixth-edit options. It could change only edit six. Each policy selected the best validation model using the same rule.

We reproduced the public validation histories. All 252 selections were committed before private scoring on two new panels per draw with three refits per panel. Identical fits under identical conditions were shared. The benchmark scores 100 times the smaller fraction of headroom recovered across the two panels and assigns −100 for a severe regression. This is a paired evaluation on 14 synthetic tasks with task-specific code. The original control scores on other panels are not directly comparable.

## Verify and inspect

From the repository root, run the following with the Python standard library.

```bash
python examples/researchers/results/expanded_ranked/summarize.py
```

This checks all 1,512 edit rows, repeated program identities, decision coverage, task contrasts and group means. The script does not rerun a model or recover private evaluation inputs. The [paired scores](paired.csv), [task estimates](tasks.csv), [draw summaries](draws.csv), [group means](families.csv), [inference](tests.csv), [leave-one-task-out estimates](sensitivity.csv), [selection counts](funnel.csv) and [validation measurements](experiments.csv) are available as CSV files.

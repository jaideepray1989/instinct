# Early adaptation versus matched Astra Max

**The follow-up did not establish a statistically significant improvement.** On seven DNN and seven generative retrieval tasks, early adaptation scored 5.062 compared with 5.289 for matched Max, a change of -0.227 Instinct points. The 95% paired task bootstrap interval was [-2.521, 2.133]. Higher is better.

| Study | Matched Max | Agent | Change | W / T / L | Exact p | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sixth edit only | 5.172 | 5.174 | +0.002 | 6 / 6 / 2 | 0.546875 | 1 |
| Early adaptation | 5.289 | 5.062 | -0.227 | 9 / 0 / 5 | 0.760864 | 1 |

The [initial study](../signal_ranked/README.md) changed only the sixth experiment. The policies selected identical finalists in 26 of 42 paired runs. This motivated a different workflow. We kept the original control decisions and evaluated both arms on fresh panels for the follow-up. Compare scores within rows. The two rows do not directly compare early and late on matched panels.

[Follow-up protocol](PLAN.md) · [Researcher](../../early_blocks/) · [Usage guide](../../../../docs/ranked-memory.md#test-a-mechanism-in-the-opening-pair)

## What changed

1. Start with the same two independent plans and train the same first experiment as Max. Reuse the opening's plan-aware recall and reflection over the full library. A new Astra Max researcher compares two hypotheses and chooses the first one. An independent reviewer checks the actual code against both plans and the source mechanism. For Substitutes in draw two, one hypothesis failed mechanism fit. That run kept the other three variants and used two independent drafts to fill the budget.
2. Test the preferred hypothesis at balanced strength in edit two. Compare the other hypothesis and a refinement in the middle pair. Favor tighter constraints if both seeds support the first result and more flexibility otherwise. Allocate the final pair using the two families' best weaker-seed gains. No extra fitting or private information enters that decision.
3. Keep only programs that beat the incumbent on both validation seeds. Within one benchmark margin (0.005 NDCG) of the strongest weaker-seed improvement, prefer the more constrained setting and then the smaller model. Keep the incumbent if no candidate passes. The new workflow uses the official explicit lock. Matched Max keeps its original highest-mean validation lock.

The [DNN grammar](../../early_blocks/dnn.py) bounds learned adjustments to relative item scores. The [GR grammar](../../early_blocks/gr.py) learns attention over visits and how much weight to leave on plausible alternatives. The registry cites the source mechanisms. The architecture combinations and initialization choices are local hypotheses.

## Selection

Across 42 runs, the researcher selected 20 core models, 13 context models, 3 independent models and 6 incumbents. The explicit rule selected a different trial from the validation-mean leader in 26 runs. It changed the finalist relative to matched Max in 42 runs. We did not score unselected trials on the private panels, so we cannot attribute the difference to any one component.

## Results by architecture and draw

| Group | Matched Max | Early | Change | W / T / L |
| --- | ---: | ---: | ---: | ---: |
| ALL | 5.289 | 5.062 | -0.227 | 9 / 0 / 5 |
| DNN | 7.314 | 6.024 | -1.290 | 2 / 0 / 5 |
| GR | 3.264 | 4.100 | +0.836 | 7 / 0 / 0 |
| Draw 1 | 6.040 | 5.404 | -0.637 | 7 / 0 / 7 |
| Draw 2 | 3.534 | 4.505 | +0.971 | 6 / 0 / 8 |
| Draw 3 | 6.293 | 5.278 | -1.014 | 7 / 0 / 7 |

| Task | Matched Max | Early | Change | Draw W / T / L |
| --- | ---: | ---: | ---: | ---: |
| dnn.catalog-center | -0.883 | -0.918 | -0.036 | 2 / 0 / 1 |
| dnn.compatibility | 11.716 | 22.581 | +10.866 | 2 / 0 / 1 |
| dnn.distinctiveness | 1.242 | 1.865 | +0.623 | 2 / 0 / 1 |
| dnn.scarcity | 2.336 | 0.000 | -2.336 | 0 / 0 / 3 |
| dnn.specialist | 8.563 | -1.428 | -9.991 | 0 / 0 / 3 |
| dnn.substitutes | 19.617 | 15.909 | -3.708 | 0 / 0 / 3 |
| dnn.veto | 8.606 | 4.162 | -4.444 | 0 / 0 / 3 |
| gr.comeback | 3.845 | 4.878 | +1.033 | 3 / 0 / 0 |
| gr.coupled-signals | 1.182 | 1.925 | +0.742 | 2 / 0 / 1 |
| gr.follow-through | 3.408 | 3.614 | +0.206 | 1 / 0 / 2 |
| gr.intent-blend | 9.617 | 13.234 | +3.617 | 3 / 0 / 0 |
| gr.organic-click | -0.039 | 0.000 | +0.039 | 2 / 0 / 1 |
| gr.price-fit | 3.644 | 3.851 | +0.207 | 2 / 0 / 1 |
| gr.return-window | 1.193 | 1.199 | +0.006 | 1 / 0 / 2 |

## Why nine wins were insufficient

Nine task wins left the average below Max. Two GR wins were smaller than 0.04 points. On DNN, the agent lost all three draws on Specialist, Veto, Substitutes and Scarcity. The 9.991-point loss on Specialist alone exceeded the sum of the seven GR gains.

On Specialist, the same opening model led validation in all three draws at 0.95560 NDCG. The selection rule preferred a three-parameter model at 0.95266 that combined the strongest match with support from other matches. Max chose a model that focused on the peak alone. The agent lost to Max in each draw. We have no private score for the discarded opening model, so this illustrates a trade-off in the selection rule without proving that a different lock would have reversed the loss.

Keep matched Max as the default. The seven GR wins warrant testing early adaptation on fresh retrieval tasks.

## Statistical design

We averaged three new two-panel receipts for each fixed finalist in each draw. Each panel used three paired refits. There were 18 disjoint panel manifests. All 84 selections were committed before scoring. Higher NDCG is better. The official score uses the lower of the two headroom fractions, scaled by 100, with −100 for a severe regression. Both workflows use six edits. Matching trial counts does not match inference costs, model priors, researcher freedom or engineering effort.

The 14 task means are the observations. We averaged three within-draw differences per task, kept all tasks and used exact two-sided Wilcoxon signed ranks with zeros dropped and ties midranked. The sample had 14 nonzero differences. Median change was +0.123. The 95% interval uses 100,000 paired task bootstrap samples. Leaving out one task at a time gives changes from -1.080 to +0.524. The raw p-value tests location under independent symmetric differences. Holm adjustment covers the two interventions. Counting six previous exploratory comparisons as well gives a Bonferroni sensitivity of 1.

This follow-up was motivated by the initial null. It estimates a policy difference on familiar tasks and frozen openings. Shared structure within families and the small sample limit inference. Performance on unseen tasks remains untested. Neither the memory API nor benchmark scoring was modified.

## Verify

From the repository root, run the independent standard-library check.

```bash
python examples/researchers/results/early_ranked/summarize.py
```

It rebuilds the private scores from [refit measurements](panels.csv), checks the [paired receipts](receipts.csv), [edits](experiments.csv), selections and group means, and enumerates the exact null. The archive's pre-run [input](protocol.sha256) and [implementation](implementation.sha256) manifests are bound in [freeze.sha256](freeze.sha256). The [decisions](decisions.csv), [paired draws](paired.csv), [tasks](tasks.csv), [families](families.csv), [draws](draws.csv), [panel repetitions](repeats.csv), [selection counts](selection.csv), [primary result](primary.csv) and [sensitivity](sensitivity.csv) are included.

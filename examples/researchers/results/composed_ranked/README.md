# Combining ranked proposals with earlier architectures

**Keep the original workflows as defaults.** In this public validation replay, expanded memory scored 0.893739 against 0.893600 for the equally provisioned Max control. Both workflows lost ground against their own previous validation locks. Max fell by 0.000223 and memory fell by 0.000023. The earlier independent Max score of 0.893822 remained higher than the new memory score.

The [previous study](../catalogue_ranked/README.md) tested on private panels. This development check used public validation NDCG@10 throughout, including for final selection. The selected validation scores are optimistic. The new workflow has no independent test score or significance claim.

## Comparison

All seven DNN and seven generative retrieval (GR) tasks have three archived proposal draws and six edits per arm. The arms shared the first five edits within each draw. Fresh GPT-6.3 Astra Max reviewers screened each new combination and ranked eligible alternatives before either final edit ran. The [plan](PLAN.md) fixed the choices and development criteria. One unit in the table equals one point of NDCG on a 0 to 1 scale. Higher is better.

The first delta is memory minus Max. Each of the next two deltas compares that arm against its own original public lock. The top three rows count task means for wins, ties and losses. Subsequent rows count task pairs in a draw or draws in a task.

| Group | Max | Memory | Difference | Max vs prior | Memory vs prior | W / T / L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All 14 | 0.893600 | 0.893739 | +0.000140 | -0.000223 | -0.000023 | 3 / 9 / 2 |
| DNN | 0.907264 | 0.907333 | +0.000068 | -0.000602 | -0.000086 | 1 / 6 / 0 |
| GR | 0.879935 | 0.880146 | +0.000211 | +0.000157 | +0.000040 | 2 / 3 / 2 |
| Draw 1 | 0.893663 | 0.893732 | +0.000069 | -0.000093 | +0.000042 | 2 / 11 / 1 |
| Draw 2 | 0.893478 | 0.893735 | +0.000257 | -0.000361 | -0.000016 | 3 / 10 / 1 |
| Draw 3 | 0.893658 | 0.893751 | +0.000093 | -0.000214 | -0.000096 | 3 / 10 / 1 |
| DNN · Catalog Center | 0.778636 | 0.779114 | +0.000478 | -0.000854 | -0.000375 | 2 / 1 / 0 |
| DNN · Compatibility | 0.974469 | 0.974469 | 0 | 0 | 0 | 0 / 3 / 0 |
| DNN · Distinctiveness | 0.937656 | 0.937656 | 0 | 0 | 0 | 0 / 3 / 0 |
| DNN · Scarcity | 0.811037 | 0.811037 | 0 | -0.003362 | -0.000227 | 0 / 3 / 0 |
| DNN · Specialist | 0.956164 | 0.956164 | 0 | 0 | 0 | 0 / 3 / 0 |
| DNN · Substitutes | 0.960842 | 0.960842 | 0 | 0 | 0 | 0 / 3 / 0 |
| DNN · Veto | 0.932046 | 0.932046 | 0 | 0 | 0 | 0 / 3 / 0 |
| GR · Comeback | 0.879602 | 0.879602 | 0 | 0 | 0 | 0 / 3 / 0 |
| GR · Coupled Signals | 0.866794 | 0.866634 | -0.000160 | +0.000160 | 0 | 0 / 2 / 1 |
| GR · Follow Through | 0.865741 | 0.865741 | 0 | -0.000070 | 0 | 0 / 3 / 0 |
| GR · Intent Blend | 0.862401 | 0.863783 | +0.001382 | +0.000239 | 0 | 3 / 0 / 0 |
| GR · Organic Click | 0.886223 | 0.886500 | +0.000277 | +0.000758 | +0.000274 | 2 / 0 / 1 |
| GR · Price Fit | 0.894865 | 0.894865 | 0 | -0.000015 | 0 | 0 / 3 / 0 |
| GR · Return Window | 0.903922 | 0.903899 | -0.000023 | +0.000027 | +0.000005 | 1 / 1 / 1 |

Two of four criteria passed. Memory led the new matched control on average and in each architecture family. It fell below its own earlier mean and changed the task-level score on five tasks, short of the planned nine. The small difference against the new control cannot justify adoption.

## What happened to the new combinations?

The [agent](../../evidence_blocks/composition.py) retains a screened standalone idea. In the other slot, it combines that idea with the opening draft named by the researcher or with an architecture that outscored it on both validation seeds. For DNN, it blends centered, scaled item utilities. For GR, it mixes item probabilities. Both branches retrain within one experiment. These are local adaptations of the operations documented in the [guide](../../../../docs/ranked-memory.md#combine-the-reviewed-operator-with-a-tested-architecture).

| Stage | Independent Max | Expanded memory |
| --- | ---: | ---: |
| Sessions | 42 | 42 |
| New combinations reviewed | 42 | 40 |
| Combinations admitted | 42 | 35 |
| Different combination programs offered | 42 | 20 |
| Combinations selected for training | 25 | 8 |
| Combinations beating the previous best mean | 5 | 2 |
| Combinations beating it on both validation seeds | 3 | 0 |
| Standalone challengers trained | 8 | 21 |
| Unchanged backups trained | 9 | 13 |

Two memory sessions lacked an admitted standalone model at opening and kept their original survivors. The reviewer rejected five new memory combinations. The [behavior diagnostic](../../evidence_blocks/diversity.py) measured how programs differed on unlabeled inputs before training. Among admitted memory combinations, the median top-choice disagreement with the standalone branch was 21.875%. The 29 memory challengers trained in either form represented 14 distinct programs, compared with 13 in the previous study. Program hashes measure source diversity. Disagreement on one input sample says little about which predictor is better.

* **Catalog Center, draw three.** Mixing the earlier slate scorer with a centroid comparison improved one seed by 0.000481 and hurt the other by 0.000171. That was enough to win the validation lock by 0.000155. The original memory workflow still scored 0.001125 higher in this pair.
* **Return Window, draw three.** The combination improved the two-seed mean by just 0.000014. Its seed differences had opposite signs. Averaged over all three draws, Max remained ahead.
* **Intent Blend.** The largest task advantage (+0.001382) came from the standalone two-head model in all three draws. Its final scores matched the earlier memory workflow exactly. It provides no evidence for the new composition rule.

## Reproduce the tables

Run these commands from the repository root.

```bash
python -m examples.researchers.results.composed_ranked.verify
python -m unittest discover -s tests -p 'test_composed_results.py'
```

The [paired data](paired.csv) include all 42 original and updated public lock scores. [Decisions](decisions.csv) include reviewer reasons, proposal modes and label-free behavior measurements. [Attempts](attempts.csv) include the supplied incumbent as edit zero and all six subsequent experiments. [Flow](flow.csv) separates admissions from training and validation wins. Columns N and K identify independent Max and expanded memory respectively.

The companion archive contains the original public locks, the 84 new public locks, the full candidate code and the recorded packets. The ranking contexts received compact views of the public inputs, complete source, observations and diagnostics. They had no policy identifiers. Coding style can suggest origin. Both policies had the same training slots and composition choices whenever the opening screen allowed them. Their reviewer votes, context length and program capacity differed. The comparison includes new judgments and a new attachment rule, so it cannot isolate the effect of either.

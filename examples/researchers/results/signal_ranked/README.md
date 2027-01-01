# Can a better sixth experiment beat matched Astra Max?

**The prespecified test did not establish an improvement at the 5% level.** Ranked memory with a choice of reviewed signal blocks scored **5.174** against **5.172** for an independent Astra Max researcher. The mean paired difference was +0.002 Instinct points. The two-sided exact signed-rank p-value was 0.546875. The 95% task bootstrap interval for the arithmetic mean was [-0.343, 0.284].

| Architecture | Matched Max | Ranked | Change | W / T / L |
| --- | ---: | ---: | ---: | ---: |
| All tasks | 5.172 | 5.174 | +0.002 | 6 / 6 / 2 |
| DNN | 7.322 | 7.135 | -0.188 | 3 / 3 / 1 |
| GR | 3.021 | 3.213 | +0.192 | 3 / 3 / 1 |

Higher scores are better. We averaged three paired draws within each of the 14 tasks. Wins, ties and losses are counted before rounding. The seven-task family estimates are descriptive.

[Protocol](PLAN.md) · [Agent](../../signal_blocks/) · [Usage guide](../../../../docs/ranked-memory.md#choose-a-signal-based-implementation) · [Earlier exploratory comparison](../expanded_ranked/README.md)

## What changed

Each task has a second reviewed implementation of its original source mechanism. DNN blocks use trainable adjustments to within-slate comparisons. GR pointers learn how strongly to favor the leading events, pool repeated visits and retain a broader fallback distribution. Source record IDs in the implementation comments refer to ingredients. The particular models are local hypotheses.

Both researchers used Astra Max. They received the same fresh plans, public features, validation histories and number of training slots. Matched Max wrote one independent trainable block. Ranked Max retrieved evidence about the two opening plans, reflected and chose up to one implementation. Each could offer a direct model and a residual attached to the incumbent. Independent relevance reviewers checked the resulting source. The only contested slot was the sixth edit. The blind rankers saw identical state and fifth draft, along with the options and training observations for their own arm, after four completed edits.

The policies have different programming freedom, evidence, context length and authoring cost. These results compare the complete workflows. They cannot identify the causal contribution of retrieval, ranking or any individual block.

## Where the mean moved

The largest task changes were DNN Scarcity (−1.798 points), GR Intent Blend (+1.002), GR Return Window (+0.691) and GR Price Fit (−0.475). The average changed direction across draws. The four other nonzero task changes were smaller than 0.3 points each.

On Scarcity the agent chose the original competitor-mass implementation in all three draws. Its residual won validation each time but lost to the independent residual on private panels in two draws. On Price Fit the agent chose the new pointer. That challenger won validation and lost on private score to an earlier independent edit in every draw. These are post-study observations. They cannot establish which design to select on a new problem.

## Selection and transfer

| Policy | Eligible | Replaced | Selected | Transferred | Confirmed | All confirmed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched Max | 42 | 23 | 7 | 6 | 1 | 7 |
| Ranked + signal blocks | 42 | 37 | 11 | 8 | 3 | 5 |

Each row covers 42 runs. Eligible counts runs with a surviving challenger. Replaced counts trained challengers. Selected counts those that won validation. Transferred requires a positive validation gain and gains on both private panels without a severe regression. Confirmed counts selected challengers meeting the official minimum gains and majority-refit rule. All confirmed includes finalists from any edit.

The ranked researcher retained mechanism records in 39 runs. It chose a new implementation in 29 runs, trained one in 26 and selected one as finalist in 7. Final programs differed across policies in 16 of 42 pairs. These are post-selection counts. The primary comparison includes every run.

## Replication by draw

| Draw | Matched Max | Ranked | Change | W / T / L |
| --- | ---: | ---: | ---: | ---: |
| Draw 1 | 5.625 | 5.791 | +0.165 | 4 / 8 / 2 |
| Draw 2 | 5.549 | 5.554 | +0.005 | 3 / 9 / 2 |
| Draw 3 | 4.340 | 4.177 | -0.163 | 3 / 9 / 2 |

All three planning contexts were new. Each drew from the same approved menu and could converge on similar proposals. The comparison uses 8 nonzero task differences. It does not count repeated draws or independent refits as additional tasks.

## Per-task results

| Task | Matched Max | Ranked | Change | Draw W / T / L | Changed finalists |
| --- | ---: | ---: | ---: | ---: | ---: |
| dnn.catalog-center | -0.766 | -0.636 | +0.130 | 1 / 1 / 1 | 2 / 3 |
| dnn.compatibility | 17.602 | 17.890 | +0.288 | 1 / 2 / 0 | 1 / 3 |
| dnn.distinctiveness | 2.284 | 2.350 | +0.066 | 1 / 2 / 0 | 1 / 3 |
| dnn.scarcity | 1.503 | -0.295 | -1.798 | 1 / 0 / 2 | 3 / 3 |
| dnn.specialist | 9.811 | 9.811 | 0.000 | 0 / 3 / 0 | 0 / 3 |
| dnn.substitutes | 12.850 | 12.850 | 0.000 | 0 / 3 / 0 | 0 / 3 |
| dnn.veto | 7.972 | 7.972 | 0.000 | 0 / 3 / 0 | 0 / 3 |
| gr.comeback | 3.935 | 3.935 | 0.000 | 0 / 3 / 0 | 0 / 3 |
| gr.coupled-signals | 1.201 | 1.201 | 0.000 | 0 / 3 / 0 | 0 / 3 |
| gr.follow-through | 1.870 | 1.870 | 0.000 | 0 / 3 / 0 | 0 / 3 |
| gr.intent-blend | 11.032 | 12.034 | +1.002 | 3 / 0 / 0 | 3 / 3 |
| gr.organic-click | 0.832 | 0.959 | +0.127 | 1 / 2 / 0 | 1 / 3 |
| gr.price-fit | 3.680 | 3.205 | -0.475 | 0 / 0 / 3 | 3 / 3 |
| gr.return-window | -1.404 | -0.713 | +0.691 | 2 / 1 / 0 | 2 / 3 |

## Measurement and limits

We fixed the code, prompts and [analysis plan](PLAN.md) before the fresh researchers ran. No earlier vote or private result was supplied. All 84 validation finalists were locked before private scoring. Each draw used two fresh panels, with three paired refits per panel. Identical programs under identical conditions shared fits. The official score multiplies the smaller fraction of NDCG headroom recovered across the two panels by 100. A severe regression receives −100. Confirmation is a separate outcome.

One prespecified two-sided Wilcoxon signed-rank test compares ranked against matched Max at α = 0.05. It discards zero differences and averages tied ranks. The exact null uses independent signs under symmetry. The median change was 0.000. The mean uses a separate 100,000-resample paired task percentile interval. Omitting each task once gives means between -0.075 and +0.141. The earlier exploratory study remains a separate result with its original multiple-comparison correction.

The same 14 synthetic tasks have been studied before. Task-specific implementations, within-family dependence and a small sample limit generalization. Neither performance on unseen tasks nor superiority over the earlier ranked policies was tested here.

## Verify

From the repository root, with Python 3.12 or later, run

```bash
python examples/researchers/results/signal_ranked/summarize.py
```

The independent verifier rebuilds scores from [panel measurements](panels.csv), checks [all six edits](experiments.csv) and [selection records](decisions.csv), then enumerates the exact null distribution. [Paired scores](paired.csv), [task means](tasks.csv), [architecture means](families.csv), [draw summaries](draws.csv), [selection counts](funnel.csv), [primary result](primary.csv) and [leave-one-out means](sensitivity.csv) are included. Checksums in [freeze.sha256](freeze.sha256) bind the study and implementation manifests. Paths in the protocol manifest are relative to the study directory in the standalone verification archive.

# Expanded ranked memory versus matched Astra Max

**Ranked memory averaged 4.552 Instinct points and matched Max averaged 3.962.** The +0.590 difference did not reach the prespecified 5% threshold. The exact two-sided signed-rank p-value was 0.1484. The paired 95% bootstrap interval for the mean was −0.004 to +1.434 points. Both workflows confirmed an improvement over the supplied incumbent in the same six of 42 runs.

| Scope | Matched Max | Expanded ranked | Difference | Wins / ties / losses |
| --- | ---: | ---: | ---: | ---: |
| All tasks | 3.962 | 4.552 | +0.590 | 6 / 6 / 2 |
| DNN | 5.494 | 5.632 | +0.137 | 2 / 4 / 1 |
| GR | 2.430 | 3.473 | +1.043 | 4 / 2 / 1 |
| Draw 1 | 2.241 | 2.894 | +0.652 | 5 / 7 / 2 |
| Draw 2 | 5.128 | 5.304 | +0.176 | 3 / 8 / 3 |
| Draw 3 | 4.518 | 5.459 | +0.942 | 5 / 9 / 0 |

Differences use unrounded values. The first three rows count outcomes on three-draw task means. Each draw row counts the 14 tasks in that draw. Higher points favor the workflow in question. Positive differences favor ranked memory.

## What changed in the search?

| Workflow | Eligible | Replaced backup | Replacement won validation | Replacement confirmed | Confirmed overall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Matched Max | 42 | 32 | 5 | 0 | 6 / 42 |
| Expanded ranked | 42 | 38 | 14 | 3 | 6 / 42 |

All 42 ranked runs retained an approved paper. Reflection also kept a mechanism record in 30 runs (12 DNN and 18 GR), covering 14 distinct records. The larger directory could change the reasoning for a proposal, but the approved block remained fixed for each task. The three draws produced 28 distinct ranked implementations and 84 independent ones before screening. Two independent residuals failed the relevance screen. Each still had a viable standalone alternative.

Only two pairs ran identical sixth programs. In 23 of 42 pairs, both workflows ended up selecting the same program. One additional pair had different finalists but tied on the worse test pack. Across draws the scores therefore favored ranked memory 13 times, tied 24 times and favored matched Max five times.

**GR intent-blend** accounted for about 62% of the net gain. Its ranked challenger learned separate scores for category satisfaction and variant dwell, combining raw values and within-session order. Multiplying the two distributions allowed a category and variant that were never seen together to score well. The model won validation in all three draws. Matched Max selected earlier experiments that also cleared the confirmation criteria. The extra points did not add a new confirmation. Without this task, the overall mean difference was +0.238.

**DNN scarcity** illustrates a transfer failure. In draw one, the ranked residual estimated how many close competitors each item faced. It narrowly improved validation NDCG from 0.81104 to 0.81158. On one private pack NDCG rose from 0.86844 to 0.87060, while on the other it fell from 0.86340 to 0.85958. The worse pack set the score at −2.721 points. Max retained the incumbent and earned zero.

## Task-level results

| Task | Max | Ranked | Difference | Draw 1 | Draw 2 | Draw 3 | Mean without task |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DNN catalog-center | 0.524 | 0.524 | 0.000 | 0.000 | 0.000 | 0.000 | +0.635 |
| DNN compatibility | 13.478 | 13.478 | 0.000 | 0.000 | 0.000 | 0.000 | +0.635 |
| DNN distinctiveness | 0.431 | 1.596 | +1.164 | +2.718 | +0.298 | +0.477 | +0.546 |
| DNN scarcity | 0.482 | -0.347 | -0.829 | -2.721 | -1.078 | +1.311 | +0.699 |
| DNN specialist | 4.697 | 4.697 | 0.000 | 0.000 | 0.000 | 0.000 | +0.635 |
| DNN substitutes | 14.175 | 14.175 | 0.000 | 0.000 | 0.000 | 0.000 | +0.635 |
| DNN veto | 4.674 | 5.301 | +0.627 | +1.882 | 0.000 | 0.000 | +0.587 |
| GR comeback | 2.044 | 2.044 | 0.000 | 0.000 | 0.000 | 0.000 | +0.635 |
| GR coupled-signals | 0.457 | 0.309 | -0.147 | +0.881 | -1.323 | 0.000 | +0.647 |
| GR follow-through | 3.035 | 3.261 | +0.226 | +0.679 | 0.000 | 0.000 | +0.618 |
| GR intent-blend | 8.432 | 13.593 | +5.161 | +7.150 | +4.208 | +4.123 | +0.238 |
| GR organic-click | -2.144 | -0.223 | +1.921 | 0.000 | -0.481 | +6.244 | +0.488 |
| GR price-fit | 3.743 | 3.743 | 0.000 | 0.000 | 0.000 | 0.000 | +0.635 |
| GR return-window | 1.443 | 1.582 | +0.138 | -1.457 | +0.843 | +1.029 | +0.625 |

Only eight task means differed. Positive ranks summed to 29 and negative ranks to 7. Of 256 sign assignments, 38 were at least as extreme as observed. The final column reports the combined mean difference after removing that row, one task at a time. The study supports keeping the expanded ranker available as an option. It does not establish a reliable gain on new tasks or isolate the effect of the added records.

## What ran

We fixed [the plan](PLAN.md) in commit `42d394e` and [the analysis](verify.py) in `6daf1d1` before private scoring. The researcher code was frozen at `787552e`. The [original six-policy comparison](../expanded_ranked/README.md) found a +0.808 point difference for the expanded library over matched Max with Holm-adjusted p = 0.129. This replication tests one contrast on fresh samples of the same familiar task distributions. The studies remain separate.

- **Shared search.** GPT-6.3 Astra at maximum reasoning produced three new draws for each of seven DNN and seven GR tasks. Each planning turn generated two experiments from a reviewed menu. The next pair saw the previous validation results. Both workflows shared all drafts and ran identical first five edits. Each challenger author saw the two opening plans. Roles used separate contexts by draw and could batch 14 tasks. No prior researcher decisions were replayed to select the new experiments.
- **Matched Max (N).** The researcher could write one independent trainable operator using public training data. The author prompt allowed descriptive access to the training inputs and labels, with no fitting or label-derived shortcuts. Operators passed a static check and a source review before execution.
- **Expanded ranked (X).** The [agent](../../expanded_ranked.py) requested up to four plan-aware records from the original notes, historical comparisons, [literature supplement](../../../research_memory/literature.md) and [700 mechanisms](../../../research_memory/mechanisms.md). Reflection had to retain an approved paper. The researcher used training inputs and the two plans to adapt the matching block. The memory interface stayed at `recall` and `reflect`.
- **Selection.** Each workflow could offer the block as a standalone model and as a residual on the incumbent. Independent reviewers checked the actual implementation for relevance. Anonymous reviewers saw the first four results, the protected fifth plan, the proposed sixth plan and eligible challengers. They voted before either remaining edit ran. Scores determined the final choice, including the option to retain the incumbent. Task budgets and author slots matched. Token cost, code freedom and access to training labels differed. Code can also reveal an approach to a blind reviewer.
- **Evaluation.** The study recorded 84 locks, each with six valid edits. The 504 budgeted edits shared 164 distinct task/program validation computations, each with two fits. All researcher roles ended before the operator created six new private packs. Each draw used two packs shared by both policies with three refits per pack. The official scorer awards 100 times the smaller fraction of NDCG headroom gained across the two packs, with −100 for severe regression. Confirmation separately requires a validation gain of at least 0.005, at least the same gain and a majority of winning refits on each pack, and no severe regression.
- **Inference.** We first averaged three paired differences per task. The only primary test was an exact two-sided Wilcoxon signed-rank test across the 14 task means, with exact zeros omitted and tied magnitudes midranked. The 95% interval resampled paired tasks 100,000 times. It estimates the mean difference, while the test uses ranks and assumes independent symmetric differences under the null. Families and draws are descriptive. The tasks share features and generators. Internal role and time separation in one workspace provides weaker isolation than external evaluation.

## Verify the results

From the repository root, run `python examples/researchers/results/replication/verify.py` with Python 3.12. The standard-library verifier checks the [measurements](measurements.json), all [edits](edits.csv), [review decisions](decisions.csv), [paired scores](pairs.csv), [task means and omissions](tasks.csv) and [summary](summary.json). Edit 0 means the incumbent won validation. Pack identifiers bind the paired measurements. The public records omit private inputs and seeds.

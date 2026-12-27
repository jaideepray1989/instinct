# Should memory replace an independent research idea?

**Uncertainty was the most selective of the three new policies.** It replaced 134 drafts across five task orders, compared with 187 for direct selection and 193 for exploration. It averaged 29.2 confirmed improvements per 50 tasks. Plain Astra Max averaged 30. All six policies agreed on confirmation for 49 of the 50 tasks in every order.

The result on written plans depends on the budget. With five slots, uncertainty and direct selection each found one additional documented winner without displacing a winner. With a sixth slot available, contextual utility found both recoverable misses. These are historical matches. An untested idea can still be valuable without a match.

[Selection code](../../modelgrove/memory/unified.py) · [Benchmark adapter](../../benchmark/combined/unified.py) · [Scorecard](../../scripts/unified_scorecard.py) · [Run data](summary.json)

## Head-to-head results

The values below are means over five orders. Discovery uses six edits per task. The fixed-five plan score replaces the fifth draft when a reserve wins. The additive score keeps all five and appends the same reserve if selected.

| Policy | Confirmed per 50 | Rate | Mean points | Fixed 5 per 175 | Additive per 175 |
|---|---:|---:|---:|---:|---:|
| Plain Max | **30.0** | **60.0%** | **11.564** | 119.0 | 119.0 |
| Evidence gate | 29.8 | 59.6% | 11.375 | 119.8 | 120.8 |
| Contextual utility | 29.8 | 59.6% | 11.375 | **120.0** | **121.0** |
| Unified selection | 29.0 | 58.0% | 11.426 | **120.0** | 120.0 |
| Unified with uncertainty | 29.2 | 58.4% | 11.471 | **120.0** | 120.0 |
| Unified with exploration | 29.0 | 58.0% | 11.381 | 119.8 | 120.0 |

All policies averaged 10/50 under the stricter supported-improvement rule. The five orders repeat the same 50 tasks and 175 prompts. They test sensitivity to order. There is only one distinct task with discordant confirmations, so this study cannot establish a general performance difference.

## Learning curve

![Confirmation rate by task position in five orders](learning-curve.svg)

All arms start each order without experience. Each block pools ten successive tasks across the five orders. The new policies enter each block with 0, 60, 120, 180 or 240 prior validation edits. They give each task at most one vote per mechanism. The order seeds are 4219, 7039, 12721, 19403 and 26003. Changes in task difficulty explain much of the movement shared with plain Max.

## A choice that changed the result

On `discovery.sets.outlier-rejection` in order 26003, plain Max proposed median rank pooling for the last slot. A soft rank pooling alternative scored 0.162 against the original's 0.019. Direct selection accepted the 0.143 advantage. Uncertainty required 0.177 and kept the original.

| Experiment | Validation RMSE reduction | Test 1 | Test 2 | Confirmed |
|---|---:|---:|---:|---|
| Median rank pooling | 3.15% | 4.73% | 6.19% | Yes |
| Soft rank pooling | 2.48% | 3.54% | 3.30% | No |

The minimum gain was 3% on **each** split. The soft pooling edit failed on validation. The labels also illustrate a limitation of broad transfer rules. The generator tagged these two pooling variants as `position` and `sharing`. Similarity to a paper under those labels can exaggerate the relevance of its evidence.

Plain Max passed this task in all five orders. Evidence gating and contextual utility passed in four. Uncertainty passed in one, direct selection and exploration in none. No policy recovered a confirmation that plain Max missed.

## What the policies learned

The new variants compare an eligible reserve with the independent idea occupying the last slot. They use the [same evidence screen and contextual estimate](../../benchmark/combined/UTILITY.md) for both sides. A draft without admissible support can stand with a base score of zero. A reserve must have a compatible source. A strong prior regression in the current task or stronger contrary evidence blocks a reserve.

The utility estimate now receives every completed validation edit, including independent drafts. Both validation seeds must improve over the leader entering the pair and the mean gain must reach the practical margin to earn +1. The reverse earns −1. Other outcomes earn zero. The score is the evidence strength plus 0.25 times contextual utility. This is a preference score and has no probability interpretation.

| Rule | Decision when eligible |
|---|---|
| Unified selection | Replace if the largest score advantage over the draft is positive. |
| With uncertainty | For each reserve subtract `0.25 × sqrt(1/(4+n_draft) + 1/(4+n_reserve))` from its advantage. Select the highest adjusted advantage only if positive. Each `n` counts distinct prior tasks in the same family for that mechanism. The margin is a heuristic, with no calibrated confidence level. |
| With exploration | Follow direct selection. When the best reserve is within its uncertainty margin of the draft, use a seeded 20% chance of trying a near-tied reserve with the fewest prior donor tasks. The evidence screen stays in force. |

Independent proposals and the original evidence-only and contextual ranking controls come from the [earlier utility study](../utility/README.md). The latter two rank eligible alternatives without scoring the displaced draft. The contextual control gives utility credit only to applied memory ideas. Comparisons of the new arms against this control change both the source of feedback and the replacement rule.

### What happened inside the six-edit budget?

The following counts cover all five orders, with 250 task runs per policy. A matched comparison requires exactly the same preceding programs as plain Max, including the other proposal in that pair. A validation win in this column means the new proposal beat the draft it displaced by any amount.

| Policy | Replacements | Became final choice | Beat plain draft / matched comparisons | Positive rewards among replacements | Positive rewards across all 1,500 edits |
|---|---:|---:|---:|---:|---:|
| Evidence gate | 231 | 33 | 105/176 | 1 | 309 |
| Contextual utility | 232 | 30 | 107/176 | 1 | 309 |
| Unified | 187 | 18 | 81/150 | 0 | 305 |
| Uncertainty | 134 | 12 | 65/115 | 0 | 307 |
| Exploration | 193 | 21 | 83/154 | 0 | 305 |

The uncertainty policy beat the displaced idea in 65 of 115 comparable decisions. None of its 134 replacements cleared the stronger reward test against the current validation leader. Thus the policy had positive outcomes to learn from, but those outcomes came from independent edits. Alternatives often competed late, when the current best model was already strong. These comparisons cannot isolate the causal value of a citation.

## Research plans

The [retained panel](../README.md) has the same 175 prompts, five locked ideas and two reserves per prompt as the previous study. The [frozen matching labels](../utility/pool.csv) came from two outcome-blind judges from the original study. A new independent annotator assigned one mechanism to each fifth draft and each reserve in shuffled order, without policy or outcome information. All arms used the same tags. No plan outcome was used to choose a reserve. Quality plans could use the completed Discovery ledger. Performance plans used paper evidence only.

To isolate selection from timing, **every prompt was eligible for review**. In the previous study the trigger was two consecutive top-choice misses within the same family. Neither recoverable miss triggered review. Applying that restriction to these decisions would leave every policy at 119/175. Both the tags and review schedule changed, so compare arms within this table.

| Policy | Reserves chosen per 175 | Misses recovered | Winners lost if replacing P5 |
|---|---:|---:|---:|
| Evidence gate | 119.0 | 1.8 | 1.0 |
| Contextual utility | 119.8 | 2.0 | 1.0 |
| Unified | 60.6 | 1.0 | 0 |
| Uncertainty | 33.2 | 1.0 | 0 |
| Exploration | 70.4 | 1.0 | 0.2 |

The first five drafts covered 119 cases. Only `p10-rollout-kv-pressure` and `oss-q003` had winners among the reserves on the remaining 56. All new policies recovered the dynamic KV admission proposal on the former. Contextual utility also recovered the width-32 GRU on the latter. In `p16-rag-ttft`, replacing the fifth proposal lost the only winner for both older memory controls in all orders and for exploration in one order. Appending preserved that winner.

## Verification and scope

We reused GPT-6.3 Astra Max's adaptive proposal scripts and cached identical validation evaluations. The scripts respond to observed validation history. The study measures the decision rules with shared generators. It uses no fresh Max calls per edit. The three reference arms reproduced all earlier programs, validation scores and selections across their 750 sessions.

All 1,500 sessions completed six valid edits in three pairs after a fixed starter and incumbent. Only a stalled pair could open the second slot of the next pair to a memory intervention. Earlier completed tasks alone supplied the cross-task ledger. There were 419 distinct task and edit combinations in 9,000 edit slots. The evaluator locked all selections before opening two freshly generated test workloads. It refit 118 distinct task and program combinations, including incumbents, with three paired seeds per workload for 708 measurements. The [scoring rule](../../benchmark/autoresearch/SCORING.md#hard-discovery) uses validation and both workloads. Point scores reflect the weaker workload's normalized gain. Fresh workloads explain why these absolute scores differ from earlier reports.

From the checkout, run the first two commands with Python 3.10 or newer. The third uses the [CPU dependencies](../../benchmark/autoresearch/requirements.txt) to rescore the paired measurements.

```bash
python -m scripts.unified_scorecard
python -m scripts.unified_scorecard --json
python -m scripts.unified_scorecard --verify
```

The public tables provide [validation and refit measurements](discovery.csv), [decision scores and margins](decisions.csv), [proposal outcomes](plans.csv) and [aggregates and hashes](summary.json). In the summary, `matched_slot_outcomes` lists wins, ties and losses against plain drafts. The reward arrays list positive, neutral and negative counts. The public files exclude private workloads and test seed identities.

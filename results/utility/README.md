# Does utility ranking learn which architecture edits to try?

**Plain Max confirmed 28 of 50 tasks.** The evidence gate averaged 27.8 and all four utility variants averaged 27.6. All six covered the same 119 of 175 proposal cases. This experiment provides no reason to enable utility ranking by default.

We evaluated GPT-6.3 Astra Max's adaptive experiment scripts with six alternative decision policies. The scripts generate proposals from the task and earlier validation results. We used the same scripts and proposal pool in every arm. This isolates the effect of choosing an intervention under a common generation strategy. It does not measure the result of asking Max for a fresh response at every step. The [earlier generation study](../complementary/README.md) used different drafts, a different review process and different test workloads. Compare policies **within** each study.

**Reproduction scope.** These tables use the [175 retained prompts](../README.md). Removing rows leaves gaps in the prior history for five retained small language model prompts. On those prompts we verify the logged review decision against the frozen pool and across policies. For every other family we can also reconstruct the trigger from preceding first-choice outcomes.

## Results

| Policy | Confirmed per 50 | Rate | Mean points | Confirmations in each order | Plans covered |
|---|---:|---:|---:|---|---:|
| Plain Max | **28.0** | **56.0%** | **10.086** | 28, 28, 28, 28, 28 | 119/175 |
| Evidence gate | 27.8 | 55.6% | 9.884 | 28, 28, 28, 27, 28 | 119/175 |
| Global utility | 27.6 | 55.2% | 9.871 | 28, 27, 28, 27, 28 | 119/175 |
| Contextual utility | 27.6 | 55.2% | 9.873 | 28, 27, 28, 27, 28 | 119/175 |
| Contextual with 20% exploration | 27.6 | 55.2% | 9.875 | 28, 27, 28, 27, 28 | 119/175 |
| Shuffled utility | 27.6 | 55.2% | 9.851 | 28, 27, 28, 27, 28 | 119/175 |

Every arm averaged 11/50 on the stricter supported-improvement test. Each column of the order counts uses the same task order across policies. The five orders repeat **50 distinct tasks**, with shared measurements for identical programs. They measure order sensitivity. Treating the 250 observations as independent tasks would overstate precision. The observed 0.4 percentage point gap between contextual utility and the gate comes from one changed confirmation in one order. This is too little evidence to establish that one policy is generally better.

## Learning curve

![Hard Discovery confirmations by task position for all six policies](learning-curve.svg)

Each block combines ten successive positions in each of five shuffled orders. A rise shared by plain Max and every memory variant can reflect which tasks occurred in that block. The difference relative to the evidence gate isolates the change more clearly. All four utility variants had identical confirmation rates by block.

| Measure | 1–10 | 11–20 | 21–30 | 31–40 | 41–50 |
|---|---:|---:|---:|---:|---:|
| Plain Max | 54% | 60% | 52% | 62% | 52% |
| Evidence gate | 54% | 60% | 50% | 62% | 52% |
| Each utility variant | 52% | 60% | 50% | 62% | 52% |
| Utility minus gate, percentage points | −2 | 0 | 0 | 0 | 0 |
| Contextual, mean prior applications at block start | 0 | 9.6 | 18.8 | 28.2 | 36.0 |
| Contextual, choices changed from base order | 1 | 6 | 9 | 5 | 11 |
| Contextual, positive application rewards | 0 | 1 | 0 | 0 | 0 |

## What changed when memory was used?

The ranker could act only after a stalled pair, and it could change only the second edit of the next pair. Over five orders each policy had 500 possible reviews. A reranking counts a change in the top eligible option relative to its evidence score in that same review. A changed selection compares the ultimately locked program against the separate evidence-gate run, including any later changes in the search path.

| Policy | Reviews with ≥2 options | Applied | Reranked | Final programs changed vs gate | Positive / neutral / negative rewards |
|---|---:|---:|---:|---:|---:|
| Evidence gate | 127 | 231 | 0 | 0 | 1 / 144 / 86 |
| Global | 131 | 233 | 31 | 7 | 1 / 149 / 83 |
| Contextual | 131 | 232 | 32 | 7 | 1 / 147 / 84 |
| Exploration | 129 | 232 | 36 | 7 | 1 / 147 / 84 |
| Shuffled | 129 | 232 | 27 | 4 | 1 / 149 / 82 |

Only 30 of the 232 interventions tried by contextual utility became final selections. A small win can lead on validation without reaching the reward threshold. The one positive application in each memory arm came from the same task and order, `discovery.sets.outlier-rejection` in order 26003. The median rank pooling intervention matched a paper on rotary embeddings through a broad position tag. Such a match is weak evidence that the cited paper motivated the improvement. The ranker estimates past outcomes for a mechanism and cannot attribute a causal effect to a paper.

### One decision that changed confirmation

In `discovery.dnn.substitutes`, sixth in order 7039, the gate favored an interaction edit for trial 8. Three earlier tasks had given interaction edits negative or neutral votes. The contextual bonus lowered its score enough for a representation edit to win. The latter produced a slightly better validation score and became the final choice.

| Policy | Selected trial | Validation NDCG@10 | Test gain 1 | Test gain 2 | Confirmed |
|---|---:|---:|---:|---:|---|
| Evidence gate | 3 | 0.960842 | +0.005707 | +0.006072 | Yes |
| Contextual | 8 | 0.961408 | +0.003205 | +0.004438 | No |

Both test gains for the new choice fell below 0.005. The gate itself lost one confirmation relative to plain Max on `discovery.sets.outlier-rejection` in order 19403. No memory policy recovered a confirmation missed by the plain control.

## Research plans

Each of 175 prompts had five fresh ordered proposals and two alternatives supplied by a separate Max reviewer with access to the paper notes and original ideas. The first proposal covered 76 cases. The first five covered 119. All policies preserved the original five. We used the same fixed prompt sequence with each completed Discovery ledger. This is a test of transfer to planning. There are no new application rewards during planning.

After two consecutive first-choice misses in the same proposal family, a memory policy could append one alternative. We computed the conditional choices before applying the routing rule. Only earlier first-choice outcomes determined whether to review. The rule triggered on **47 cases**, including 17 of the 56 misses. The gate, global, contextual, exploration and shuffled policies appended 38.8, 38.6, 38.4, 38.4 and 38.8 ideas per order respectively. None covered an additional case.

Just two misses had a documented winner anywhere in the reserve pool. **Neither triggered review.** They involved dynamic admission based on free KV pages (`p10-rollout-kv-pressure`) and a width-32 GRU instead of mean pooling (`oss-q003`). With perfect selection and unrestricted review, the fixed pool could cover at most 121/175. This ceiling is a retrospective diagnostic. The test cannot establish whether a novel idea without a documented match would work.

Two separate Max judges classified the shuffled proposals against intervention descriptions without winner labels, policy identities or proposal positions. A hit required agreement on the same documented winner. Both judges used the same model family and may share biases.

## How the comparison ran

1. Two Max researchers used the participant packets to write adaptive experiment generators for disjoint sets of tasks. Each starts with two independent edits. The next two rounds each supply two new drafts and three possible alternatives conditioned on earlier trials. The first draft of every pair is protected. The [policy guide](../../benchmark/combined/UTILITY.md) describes the eligibility rules, utility update, and permutation control.
2. Each policy started with an empty ledger in each of five orders. We shuffled the sorted task IDs with Python's `random.Random` using 4219, 7039, 12721, 19403 and 26003. Only complete earlier tasks donated outcomes. The gate also saw the current task's validation history and 32 notes from 30 arXiv papers. It used the same scripted review rules in every memory arm.
3. All 1,500 sessions completed six edits after the fixed starter and incumbent, with zero invalid edits. The 9,000 edit slots contained 405 distinct task and edit combinations. Each used two validation seeds. Identical programs reused the same measurements within a task. The five orders and six arms shared those fits.
4. We locked all selections before test scoring. Two private workloads each used three matched refit seeds. There were 113 distinct task and program pairs including incumbents, yielding 678 held-out measurements. Test results never entered the ledger. Refit scores and program fingerprints are in [discovery.csv](discovery.csv).
5. [Hard Discovery scoring](../../benchmark/autoresearch/SCORING.md#hard-discovery) requires a gain of 0.005 NDCG@10 or a 3% error reduction on validation and both test workloads, a majority of paired seed wins on each test workload and no severe regression. Points measure the weaker workload's normalized gain, with a penalty for severe regressions. Supported improvements also clear the interval test.

## Verify the results

From the source checkout, Python 3.10 or newer can recompute the tables, task order alignment, validation rewards, prior donor checks, plan triggers and file hashes without third-party packages. With the [CPU dependencies](../../docs/quickstart.md#train-and-score-a-model), add `--verify` to rescore all locked choices from paired measurements.

```bash
python -m scripts.utility_scorecard
python -m scripts.utility_scorecard --json
python -m scripts.utility_scorecard --verify
```

The public tables allow rescoring. They omit the private workloads, seed identities, full candidate sources and judge packets. For a new evaluation, use new independent workloads and freeze all decisions before refitting. The run used Python 3.12.14 and PyTorch 2.7.1+cpu.

* [Summary and input hashes](summary.json) and [learning curve](learning-curve.svg)
* [Locked sessions](discovery.csv) and [review decisions](decisions.csv). Join on `order`, `policy`, `position` and `task`. The review `step` is 6 or 8. Negative and zero rewards are distinct from a blank reward.
* [Plan outcomes](plans.csv), [candidate matches and recorded review flags](pool.csv). Join on `id`. An `extra` value of 0 means no addition. Values 1 and 2 refer to `m1` and `m2`.

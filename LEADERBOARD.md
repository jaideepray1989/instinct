# Instinct leaderboard

Which policy finds better architectures in six edits? Each study compares GPT-6.3 Astra Max policies on **50 Hard Discovery tasks**. The last three columns show how often each policy identified a documented winner across **175 research plans** and how many extra ideas it used.

[Unified selection](#unified-selection) · [Utility ranking](#utility-ranking) · [Complementary generation](#complementary-generation) · [Read the columns](#read-the-columns) · [Verify the tables](#verify-the-tables) · [Contribute a comparison](#contribute-a-comparison)

**Compare policies within each table.** The studies used different test workloads, and some used different proposal generators. Rank depends only on confirmed improvements. Equal counts share a rank. Points and plan coverage show how the same policy performed on other measures.

**Coverage in 0.6.0.** We recomputed all proposal scores on the 175 cases shared by the historical studies and the 178-case release. The tables preserve the recorded choices and omit 25 cases outside this distribution. Discovery uses all 50 tasks. [Cohort and limits](results/README.md)

## Unified selection

Should a policy replace a draft with a suggestion from memory? Plain Max led on confirmations. A single task, [outlier rejection](results/unified/README.md#a-choice-that-changed-the-result), accounted for every difference in confirmation across policies. Contextual utility covered the most plans when a sixth idea was allowed.

<!-- unified -->

| Rank | Policy | Confirmed / 50 | Supported / 50 | Mean points | Five / 175 | Up to six / 175 | Extras / 175 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Plain Max | 30 | 10 | 11.564 | 119 | 119 | 0 |
| 2 | Evidence gate | 29.8 | 10 | 11.375 | 119.8 | 120.8 | 119 |
| 2 | Contextual utility | 29.8 | 10 | 11.375 | 120 | 121 | 119.8 |
| 4 | Unified with uncertainty | 29.2 | 10 | 11.471 | 120 | 120 | 33.2 |
| 5 | Unified selection | 29 | 10 | 11.426 | 120 | 120 | 60.6 |
| 5 | Unified with exploration | 29 | 10 | 11.381 | 119.8 | 120 | 70.4 |

<!-- /unified -->

Each row averages five runs with the same 50 tasks in different orders. This tests how prior experience affects decisions. A score of 29.2 means 146 confirmations across five passes through 50 distinct tasks. Each run used the same 175 plans. Every plan was eligible for review. With five slots, a selected alternative replaced the fifth idea.

[Study and limitations](results/unified/README.md) · [Task scores](results/unified/discovery.csv) · [Plan matches](results/unified/plans.csv) · [Decisions](results/unified/decisions.csv)

## Utility ranking

Does learning from earlier edits help choose the next one? All four utility variants tied on confirmations, including the shuffled control. Only two missed plans had a winning alternative available. Neither met the rule for review.

<!-- utility -->

| Rank | Policy | Confirmed / 50 | Supported / 50 | Mean points | Five / 175 | Up to six / 175 | Extras / 175 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Plain Max | 28 | 11 | 10.086 | 119 | 119 | 0 |
| 2 | Evidence gate | 27.8 | 11 | 9.884 | 119 | 119 | 38.8 |
| 3 | Global utility | 27.6 | 11 | 9.871 | 119 | 119 | 38.6 |
| 3 | Contextual utility | 27.6 | 11 | 9.873 | 119 | 119 | 38.4 |
| 3 | Contextual with exploration | 27.6 | 11 | 9.875 | 119 | 119 | 38.4 |
| 3 | Shuffled utility | 27.6 | 11 | 9.851 | 119 | 119 | 38.8 |

<!-- /utility -->

Rows again average five orders of the same tasks. Each policy kept all five original ideas. Memory could append an idea after two consecutive first-choice misses in the same family. Both this study and unified selection used adaptive scripts written by Max and reused measurements for identical programs. The scripts chose edits from validation history without calling Max for every edit.

[Study and limitations](results/utility/README.md) · [Task scores](results/utility/discovery.csv) · [Plan matches](results/utility/plans.csv) · [Proposal pool](results/utility/pool.csv)

## Complementary generation

Can a second idea rescue a stalled search? The evidence gate confirmed the most improvements. Independent generation earned the most points. Complementary generation beat plain Max on two tasks and lost none, with a paired 95% interval of 0 to 10 percentage points for the difference in confirmation rates.

<!-- complementary -->

| Rank | Policy | Confirmed / 50 | Supported / 50 | Mean points | Five / 175 | Up to six / 175 | Extras / 175 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Evidence gate | 29 | 11 | 15.178 | 141 | 142 | 24 |
| 2 | Independent generation | 28 | 12 | 16.557 | 141 | 141 | 175 |
| 3 | Complementary generation | 27 | 11 | 15.898 | 141 | 141 | 173 |
| 4 | Plain Max | 25 | 10 | 14.437 | 141 | 141 | 0 |

<!-- /complementary -->

These are counts from one run per policy. Plain Max and the evidence gate reused earlier locked choices. The other policies shared the opening experiments and could generate new drafts as their results diverged. The six-edit budget left inference costs unequal. All policies preserved the first five ideas for each plan.

[Study and limitations](results/complementary/README.md) · [Task scores](results/complementary/discovery.csv) · [Plan matches](results/complementary/plans.csv) · [Paired intervals](results/complementary/summary.json)

## Read the columns

* **Confirmed** counts tasks where the locked model beat the incumbent by the required margin on validation and both private workloads. It also had to win at least two of three paired refits on each workload and avoid severe regressions.
* **Supported** counts confirmations that also cleared the margin at the lower end of the paired 95% interval on both workloads.
* **Mean points** averages the normalized gain on each task’s weaker workload, including failures. A severe regression scores −100. See the [Hard Discovery thresholds and formula](benchmark/autoresearch/SCORING.md#hard-discovery).
* **Five** and **Up to six** count plans with at least one documented winner under each idea budget. **Extras** counts plans that used a sixth idea. An idea without a historical match might still work. The [proposal benchmark](benchmark/proposals/README.md) scores matches without training the proposed models.

## Verify the tables

Run this from a source checkout with Python 3.10 or newer. It recomputes all three scorecards from the recorded measurements, checks them against the published summaries and compares the resulting tables with this page. It runs offline with the standard library.

```bash
python -m scripts.leaderboard --check
```

Use [the CPU verification commands](docs/results.md#reproduce-a-table) to rescore the saved paired refits. Neither check generates new proposals or trains models. A [fresh evaluation](docs/evaluation.md) needs independent decisions and new private test workloads.

## Contribute a comparison

Follow the [evaluation guide](docs/evaluation.md#report-a-comparison) and [contribution guide](CONTRIBUTING.md#submit-a-change) to open a pull request.

1. Describe the agent, model settings, tools, code revision, task list and costs. Explain which decisions and measurements you reused. Compare against a control on the same tasks, budgets and test workloads.
2. Lock choices before scoring. Report per-task gains, failed attempts and paired outcomes. For plans, include case IDs, the idea budget and judge settings. Keep private packs, credentials and local ledgers out of the submission.
3. Include shareable measurements and a command to rebuild the scores. Keep new workloads in their own comparison. To refresh the generated tables after a scorecard change, run `python -m scripts.leaderboard --write` and review the diff.

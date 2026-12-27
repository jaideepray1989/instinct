# Reproducing the policy studies

[Leaderboard](../LEADERBOARD.md) · [Measurement guide](../docs/results.md) · [Architecture scores](../benchmark/autoresearch/SCORING.md)

All three studies use 50 Hard Discovery tasks with six edits each. Each table has its own test workloads. Keep policies in the same table when comparing scores.

| Study | Question | Offline verifier |
|---|---|---|
| [Complementary generation](complementary/README.md) | Does a new proposal rescue a stalled search? | `python -m scripts.scorecard` |
| [Utility ranking](utility/README.md) | Do rewards for previous edits improve ranking? | `python -m scripts.utility_scorecard` |
| [Unified selection](unified/README.md) | Should a reserve replace the original draft? | `python -m scripts.unified_scorecard` |

Run `python -m scripts.leaderboard --check` to verify all tables. Add `--verify` to the individual scorecards in the [CPU environment](../docs/quickstart.md#train-and-score-a-model) to rescore the recorded paired measurements.

## Proposal panel in version 0.6.0

All 178 cases in [Research Proposals](../benchmark/proposals/README.md) can be evaluated. The three historical comparisons share **175** of them. The other three, `q01-ads-cvr-mixed-features`, `q43-tree-species-from-bark` and `p15-all-reduce-suspect`, were outside the recorded panel.

We took the intersection of the original evaluation IDs with the released catalog. We removed 25 entries from the earlier 200-plan comparison, including their match flags and per-policy decisions. We preserved the order of the remaining cases, renumbered their positions and recomputed counts, rates and paired intervals. The architecture scores use all 50 tasks and are unchanged.

These are **filtered historical results**. No researcher or judge was queried again. Decisions made during the original sequence stay fixed. Five retained small language model prompts have gaps in their family history. For those prompts the [utility verifier](../scripts/utility_scorecard.py) checks the recorded review flags against each policy and order. It cannot infer the trigger independently from the filtered sequence. For the other families it also recomputes the trigger from previous misses.

Each study records outcomes for the first five ideas. A reserve that matches a winner already covered by an earlier idea earns no additional coverage. A proposal that has no historical match remains untested.

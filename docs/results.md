# Results and verification

Start with the [240-task leaderboard](../LEADERBOARD.md#architecture-research-on-240-tasks). The [paired protocol](benchmark.md) reports coverage, success on each suite, measured model gains and pairwise differences. Run the first command with only Python 3.12 or newer. The second uses the [CPU dependencies](benchmark.md#run-a-new-round).

```bash
python -m benchmark replay --require-all --html instinct.html
python -m benchmark replay --require-all --verify
```

Keep the following results separate because they answer different questions.

- **Trained architectures.** Did the new model beat the old one on held-out data?
- **Heuristic learning.** When did earlier experiments improve a later research decision?
- **Ranking tradeoffs.** Could the agent improve one objective without sacrificing the other?
- **Harness optimization.** Did a reusable prompt and tool policy improve on new examples?
- **Research proposals.** Did an idea match a past experiment that worked?
- **Code search.** Did the assistant return the right notes?

[Leaderboard](../LEADERBOARD.md) · [Scoring rules](../benchmark/autoresearch/SCORING.md) · [Check the numbers yourself](#reproduce-a-table)

## Harness optimization

Across [six GPT-6 Luna architecture harnesses](../benchmark/harnesses/README.md), the unoptimized harnesses averaged **70.40/100**, supervised Harness² **69.73** and GEPA **68.01**. Both methods improved replication review and lost ground on plateau rescue. Each harness contributes equally, with one policy frozen per optimizer seed. Run `python -m benchmark.harnesses replay` to recalculate the scores.

The default [OSS Resilience comparison](../benchmark/harnesses/oss/resilience/README.md#results-with-gpt-6-luna-low) requires a correct tool decision and two plans, one before and one after a configuration change. On six harnesses using GPT-6 Luna at low effort, supervised Harness² scored **52.71/100**, GEPA **46.52** and Unoptimized **40.76**. With the same selected prompts and the helper disabled, the optimizers scored 41.88 and 42.50 respectively. Run `python -m benchmark.harnesses.oss.resilience.report` for the breakdown on 94 held-out requests.

On the [single-plan Hard setting](../benchmark/harnesses/oss/hard/README.md) with the same original Luna low responses, supervised Harness² scored **76.31/100**, GEPA **74.04** and Unoptimized **73.77**. The [paired comparison](../benchmark/harnesses/oss/hard/README.md#json-decoding-and-comparison-with-the-previous-run) separates changes due to JSON decoding from optimizer effects. Run `python -m benchmark.harnesses replay --difficulty hard` for that study or `python -m benchmark.harnesses replay --difficulty standard` for the simpler medium-effort study.

## Architecture experiments

| Question | What happened | Evidence |
|---|---|---|
| How should Luna spend its probe budget? | Across 240 tasks in three orders, GEPA confirmed 50.69%, Harness² 57.22% and a fixed portfolio 60.42%. GEPA used two test probes per task. The others used eight. | [Architecture selection study](../benchmark/harness/README.md) · [Paired decisions](../benchmark/harness/results/paired.csv) |
| Does memory rescue missed improvements? | On 50 Hard Discovery tasks, evidence-gated memory confirmed 29 improvements, independent generation 28, complementary generation 27 and plain Max 25. | [Four-policy study](../results/complementary/README.md) · [CSV](../results/complementary/discovery.csv) |
| Should a memory idea replace an independent draft? | It didn't help here. With a margin for uncertainty, memory replaced 134 drafts over five orders and confirmed 29.2 improvements per 50 tasks. Plain Max confirmed 30. Only one task differed. | [Unified selection](../results/unified/README.md) · [Decision log](../results/unified/decisions.csv) |
| Does learning from earlier edits improve the ranking? | It didn't help here either. Over five orders of 50 tasks, the evidence gate averaged 27.8 confirmations and every utility variant 27.6. All six policies started from the same drafts and covered 119 of 175 plans. | [Ranking study](../results/utility/README.md) · [Learning curve](../results/utility/learning-curve.svg) |
| Does reflection restart a stalled search? | The difference was small. Across 30 tasks in three orders, Astra High with Combined Reflection confirmed 45 of 90 breaks on the first pack. Plain Astra High confirmed 44, and papers alone 47. | [Paired results and replication](../benchmark/combined/RESULTS.md) |
| How strong is a simple control? | Beating the starter is easy. Seven random tries improved 83 of 100 starter models in the first three suites. They matched the best design on the menu on 48 of the 91 tasks where that design had a practical gain. | [Control results](../benchmark/autoresearch/README.md#what-the-control-achieved) · [Current baselines](../benchmark/autoresearch/BASELINES.md) |

The [Hard Discovery rules](../benchmark/autoresearch/SCORING.md#hard-discovery) ask for an improvement over a strong model on validation and on two separate test workloads. Look at individual tasks as well as the averages, because a few large gains can lift a mean.

These are small CPU experiments. They don't predict accuracy, latency or training cost in production.

### Which tasks changed the result?

In the [four-policy study](../results/complementary/README.md#where-outcomes-changed), the evidence gate confirmed four more improvements than plain Max. The chart shows which tasks accounted for the differences across all four policies.

[![The policies agreed on 44 tasks. On the other six, plain Max confirmed substitutes. Complementary generation also confirmed letter case and occluded digits. The evidence gate confirmed those three plus call or index and member access. Independent generation confirmed letter case, occluded digits, call or index and burst count.](figures/policy-comparison.svg)](figures/policy-comparison.svg)

Only the evidence gate confirmed **member access**, and only independent generation confirmed **burst count**. Each policy had six edits per task, but inference costs differed. You can check each outcome in the [task scores](../results/complementary/discovery.csv) under `confirmed`.

## Research plans and retrieval

- **Plans.** On 175 of the [178 proposal cases](../benchmark/proposals/cases/README.md), the first five ideas covered 141 documented winners. Evidence-gated memory added one. [Plan outcomes](../results/complementary/plans.csv) show which prompts changed. The archive can't say whether an untested idea would work.
- **Retrieval.** `python -m core benchmark` compares search methods on the [assistant's tutorial examples](assistant.md#try-the-modeling-assistant-in-30-seconds). Treat it as a check that search works, not as evidence about other repositories.

## Reproduce a table

Run these from the root of a checkout, an extracted [benchmark kit](kit.md#verify-the-recorded-results) or an [offline evaluator bundle](quickstart.md#offline-evaluator-bundle).

### With Python only

Python 3.12 or newer is enough. Nothing is downloaded or trained. This command checks the [leaderboard tables](../LEADERBOARD.md#verify-the-tables) against the recorded measurements.

```bash
python -m scripts.leaderboard --check
```

For the earlier [architecture selection study](../benchmark/harness/README.md), use `python -m benchmark.harness replay`. It recalculates all 240 task outcomes across three orders.

To print a single memory study, use one of these. In order, they cover complementary generation, utility ranking and unified selection. Add `--json` for machine-readable output.

```bash
python -m scripts.scorecard
python -m scripts.utility_scorecard
python -m scripts.unified_scorecard
```

These check the proposal cases. The first recomputes winners, effects and paired support for the 106 open-source (OSS) cases. The second [also checks the experiment files](../benchmark/proposals/oss/README.md#verify-the-saved-snapshot) against their hashes. The third covers the 72 original cases.

```bash
python -m scripts.validate_oss
python benchmark/proposals/oss/bench.py validate
python benchmark/proposals/archive/verify.py
```

### With the CPU environment

After the [CPU setup](quickstart.md#train-and-score-a-model), `--verify` also checks the saved validation choices and paired refit scores.

```bash
python -m scripts.scorecard --verify
python -m scripts.utility_scorecard --verify
python -m scripts.unified_scorecard --verify
```

These verify the architecture archive and the three-way reflection study.

```bash
python -m benchmark.autoresearch.report --check
python -m benchmark.combined.report --check
```

All of these commands recompute scores from saved evidence. A [fresh evaluation](evaluation.md) needs new proposals, new test workloads and independent locks, and its results can differ. When you publish a comparison, name the exact revision, tasks, model settings, costs, exceptions and any measurements you reused.

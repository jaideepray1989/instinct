# Instinct documentation

Instinct tests ML research decisions. Pick a task, run a fixed number of experiments, lock one model, then score it on held-out data. The same tools work for a person, a script or an agent.

![Validation scores guide the search. After locking one model, Instinct refits it and the reference model on matching seeds.](figures/experiment.svg)

## Start here

| I want to… | Read this | I end up with |
|---|---|---|
| Evaluate a new research agent | [Illustrated evaluation guide](agent-evaluation.md) | A 12-task pilot, a full comparison plan and a worked scorecard |
| Benchmark a local researcher | [Paired benchmark](benchmark.md) | A matching control, per-task measurements and a shareable result file |
| Train and score one model | [Quickstart](quickstart.md#train-and-score-a-model) | Three paired test scores |
| Understand a successful change | [Architecture example](architecture-example.md) | Four trained models and a replayed comparison |
| Run a blind trial | [Blind evaluation walkthrough](evaluation.md#run-a-blind-transfer-trial) | A participant packet, a locked choice and a private score |
| Optimize a prompt and tool policy | [Harness Optimization](../benchmark/harnesses/README.md) | 12 harnesses covering architecture research and OSS tool use |
| Check the published numbers | [Results and verification](results.md) | The leaderboard, rebuilt from saved measurements |
| Score written ideas without training | [Research Proposals](../benchmark/proposals/README.md) | Matches against historical experiments |
| Search notes and record my own experiments | [Assistant](quickstart.md#try-the-assistant), then the [memory guide](../MEMORY.md#record-a-new-experiment) | A local SQLite ledger |
| Connect a coding agent | [Reflection guide](../REFLECT.md) | Reviewed evidence for each decision |
| Add a task or fix the evaluator | [Contributor guide](../CONTRIBUTING.md) | A tested change |

Something not working? See [troubleshooting](quickstart.md#troubleshooting).

## Benchmark reference

- [The six suites and their tasks](../benchmark/autoresearch/README.md#choose-a-suite)
- [Evaluation protocol](../benchmark/autoresearch/PROTOCOL.md) covers data access, fixed resources and the trust boundary.
- [Scoring rules](../benchmark/autoresearch/SCORING.md) define practical gains, confidence intervals and points.
- [Configuration files](../benchmark/autoresearch/README.md#configuration-files) set the budgets and seeds.
- [Diagnosis, Discovery and Interactions](../benchmark/autoresearch/RESEARCH.md) have their own submission steps.
- [Baseline search policies](../benchmark/autoresearch/BASELINES.md) give your agent something to beat.
- [Report a comparison](evaluation.md#report-a-comparison) lists what to publish with your scores.

## Memory studies

- [Heuristic Learning](../benchmark/heuristics/README.md) compares cold and experienced researchers on 56 targets. [Pilot results](../benchmark/heuristics/results/README.md)
- [Ranking tradeoffs](../benchmark/tradeoffs/README.md) tests memory on 24 pairs of real search, video, retail, news and delivery objectives. [Results by task](../benchmark/tradeoffs/results/README.md)
- [Ranked memory](ranked-memory.md) follows one paper mechanism from the opening plans to a sixth experiment, with a runnable example and results for 35 tasks.
- [Four policies on the same tasks](../results/complementary/README.md)
- [Combined Reflection](../benchmark/combined/README.md) joins paper notes with earlier trials.
- [Selective memory](../benchmark/combined/SELECTIVE.md) decides when to consult the evidence.
- [Evidence-gated ranking](../benchmark/combined/EVIDENCE.md) decides whether to reorder ideas.
- [Complementary generation](../benchmark/combined/COMPLEMENTARY.md) looks for a missing experiment.
- [Learning from experiments](../benchmark/combined/EXPERIENCE.md) feeds your own trials back into the review.

## Project

[Technical report](technical-report.md) · [Leaderboard](../LEADERBOARD.md) · [Benchmark kit](kit.md) · [Changes](../CHANGELOG.md) · [Release checks](release.md) · [GitHub settings](github-settings.md) · [Source and dataset terms](../THIRD_PARTY.md) · [Citation](../CITATION.cff)

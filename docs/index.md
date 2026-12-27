# Instinct documentation

Instinct evaluates ML research decisions. Choose a task, collect validation feedback under a fixed budget, then score the locked choice. The same tools support a human researcher, a scripted control or an agent.

[Technical report](technical-report.md) · [Leaderboard](../LEADERBOARD.md) · [Architecture example](architecture-example.md) · [Download v0.5.0](https://github.com/jaideepray1989/instinct/releases/tag/v0.5.0)

## Get started

| I want to… | Start here | Output |
|---|---|---|
| Train one model locally | [CPU quickstart](quickstart.md#train-and-score-a-model) | A score with three paired refits |
| Reproduce a successful edit | [Demand and capacity example](architecture-example.md) | Four trained models and two archived comparisons |
| Test my own agent | [Blind Transfer tutorial](evaluation.md#run-a-blind-transfer-trial) | A participant packet, locked choice and private assessment |
| Reproduce reported numbers | [Results and verification](results.md) | Counts, effect sizes and paired comparisons |
| Compare proposals without training | [Research Proposals](../benchmark/proposals/README.md) | Ranked matches against historical experiments |
| Store and reuse experiment history | [Assistant setup](quickstart.md#try-the-assistant) and [memory API](../MEMORY.md#record-a-new-experiment) | A local SQLite ledger |
| Add a task or improve the evaluator | [Contributor guide](../CONTRIBUTING.md) | A tested change with provenance |

## Run an evaluation

1. Choose the [suite](../benchmark/autoresearch/README.md#choose-a-suite), [agent interface](evaluation.md) and [baseline](../benchmark/autoresearch/BASELINES.md). Decide which metric matters before starting.
2. Set the [experiment budget](../benchmark/autoresearch/README.md#configuration-files). For a blind run, follow the [data access protocol](../benchmark/autoresearch/PROTOCOL.md) and the [code review guidance](../SECURITY.md).
3. Track failed attempts, freeze the selection and score only once. Read the [scoring rules](../benchmark/autoresearch/SCORING.md) before interpreting practical gains or confidence intervals.
4. [Report the comparison](evaluation.md#report-a-comparison). Keep the raw paired measurements and document which runs shared observations.

## Research with memory

* [Search code and playbooks](assistant.md) or [track a new run in Python](../MEMORY.md).
* [Connect a coding agent](../REFLECT.md) and [combine paper evidence with validation trials](../benchmark/combined/README.md).
* [Review a stalled pair](../benchmark/combined/SELECTIVE.md), [decide whether to change its ranking](../benchmark/combined/EVIDENCE.md) or [generate a missing experiment](../benchmark/combined/COMPLEMENTARY.md).
* [Inspect the four policies on the same panel](../results/complementary/README.md).

## Reference

[CLI troubleshooting](quickstart.md#troubleshooting) · [Source and dataset terms](../THIRD_PARTY.md) · [Changes](../CHANGELOG.md) · [Release checks](release.md) · [GitHub settings](github-settings.md) · [Citation](../CITATION.cff)

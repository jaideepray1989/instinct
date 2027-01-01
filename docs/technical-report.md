# Instinct technical report

**Instinct: A benchmark for ML architecture research agents**

Instinct contributors · Technical report · 27 December 2026 · v0.6.0

[Read the paper (PDF)](instinct-report.pdf) · [Leaderboard](../LEADERBOARD.md) · [BibTeX](../CITATION.bib) · [CITATION.cff](../CITATION.cff)

> This report covers the historical memory studies. For the current 240-task comparison, including the recalibrated Diagnosis and Interactions tasks, use the [leaderboard](../LEADERBOARD.md) and [protocol guide](benchmark.md).

## Main finding

**An idea can beat the one it replaced and still not improve the model.** In the [unified selection study](../results/unified/README.md), the uncertainty policy replaced 134 drafts with ideas from memory. In 115 of those cases both could be compared on validation, and the replacement won 65. But none of the 134 beat the current best model by the required margin with both seeds improving.

Plain Astra Max confirmed 30 improvements per 50 tasks. The uncertainty policy averaged 29.2, and one task explains the whole gap.

The report covers these two comparisons, how the evaluator locks a model, and why extra ideas for a plan need their own budget. The [worked example](architecture-example.md) follows one successful architecture from public validation to two held-out workloads.

Version 0.6.0 uses the [175 plans](../results/README.md) kept from the historical studies. Architecture scores and the original decisions are unchanged.

## Trace the evidence

| Section of the report | Code and measurements |
|---|---|
| Benchmark design | [Task suites](../benchmark/autoresearch/README.md) · [Protocol](../benchmark/autoresearch/PROTOCOL.md) · [Scoring](../benchmark/autoresearch/SCORING.md#hard-discovery) |
| Selection policies | [Task scores](../results/unified/discovery.csv) · [Individual decisions](../results/unified/decisions.csv) · [Plan coverage](../results/unified/plans.csv) |
| Comparison studies | [Complementary generation](../results/complementary/README.md) · [Utility ranking](../results/utility/README.md) |
| Example | [Candidate definitions](../benchmark/autoresearch/discovery/proposals.jsonl#L30) · [Paired measurements](../benchmark/autoresearch/results/discovery-hard/refits.jsonl#L30) |

Three commands check the numbers. The first needs only Python 3.12 or newer. The others need the [CPU environment](quickstart.md#train-and-score-a-model).

```bash
python -m scripts.leaderboard --check
python -m scripts.unified_scorecard --verify
python -m examples.architecture_example --train
```

They compare the historical memory tables with their measurements, recheck saved paired scores, and retrain the four example models on public data.

## How to cite

Use the [BibTeX entry](../CITATION.bib). In your methods, give the Git commit, task set, test workload protocol, budgets for edits and inference, model and policy. If you reuse measurements, name the study and say which work you repeated.

The five orders cover the same 50 tasks. Don't count them as 250 different problems.

## Typeset the report

The [report source](report/build.py) contains the fixed v0.6.0 tables and figure. On Debian, install the `fonts-liberation` package and build in a separate Python environment.

```bash
python -m pip install reportlab==4.4.9
python docs/report/build.py
```

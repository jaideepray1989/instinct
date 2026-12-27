# Instinct technical report

**Instinct: A benchmark for ML architecture research agents**

Instinct contributors · Technical report · 27 December 2026 · v0.6.0

[Read the paper (PDF)](instinct-report.pdf) · [Leaderboard](../LEADERBOARD.md) · [BibTeX](../CITATION.bib) · [CITATION.cff](../CITATION.cff)

## Main finding

A replacement can beat a discarded draft and still fail to improve the current model. In the [unified selection study](../results/unified/README.md), the uncertainty policy won 65 of 115 comparable validation decisions against the draft it displaced. None of its 134 replacements beat the leader entering the pair by the required margin with both seeds improving. Plain Astra Max confirmed 30 improvements per 50 tasks. Uncertainty averaged 29.2, with the entire gap attributable to one task.

The report explains the two comparison points, how the evaluator locks a model and why extra plan coverage needs a separate budget. The [worked example](architecture-example.md) follows one successful architecture from the public validation fits to two held-out workloads.

The 0.6.0 report uses [175 retained plans](../results/README.md) from the historical studies. Architecture scores are unchanged. The original routing decisions remain fixed.

## Trace the evidence

| Report section | Implementation and measurements |
|---|---|
| Benchmark design | [Task suites](../benchmark/autoresearch/README.md) · [Protocol](../benchmark/autoresearch/PROTOCOL.md) · [Scoring](../benchmark/autoresearch/SCORING.md#hard-discovery) |
| Selection policies | [Task scores](../results/unified/discovery.csv) · [Individual decisions](../results/unified/decisions.csv) · [Plan coverage](../results/unified/plans.csv) |
| Comparison studies | [Complementary generation](../results/complementary/README.md) · [Utility ranking](../results/utility/README.md) |
| Example | [Candidate definitions](../benchmark/autoresearch/discovery/proposals.jsonl#L30) · [Paired measurements](../benchmark/autoresearch/results/discovery-hard/refits.jsonl#L30) |

Run `python -m scripts.leaderboard --check` with Python 3.10+ to compare all three tables to their underlying measurements. The [CPU environment](../benchmark/autoresearch/requirements.txt) also supports `python -m scripts.unified_scorecard --verify` and `python -m examples.architecture_example --train`. The first command checks saved paired scores. The second retrains the four example models on public data.

## How to cite

Use the [software citation](../CITATION.bib) and identify the Git commit, task set, test workload protocol, edit and inference budgets, model identifier and policy. For reused measurements, name the specific study and describe which work you repeated. The five orders use the same 50 tasks. Do not count them as 250 different problems.

## Typeset the report

The [report source](report/build.py) contains the fixed v0.6.0 tables and figure. Build it in a separate environment on Debian with the `fonts-liberation` package installed.

```bash
python -m pip install reportlab==4.4.9
python docs/report/build.py
```

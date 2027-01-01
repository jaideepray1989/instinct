# Instinct

[![Tests and packaging](https://github.com/jaideepray1989/Instinct/actions/workflows/test.yml/badge.svg)](https://github.com/jaideepray1989/Instinct/actions/workflows/test.yml)
[![CPU experiments](https://github.com/jaideepray1989/Instinct/actions/workflows/autoresearch.yml/badge.svg)](https://github.com/jaideepray1989/Instinct/actions/workflows/autoresearch.yml)
[![Code license](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

**Instinct measures how well a research agent improves machine learning architectures.** The agent gets a task, a fixed number of experiments and validation scores. Instinct then locks the model it chose, retrains that model and the baseline on the same seeds, and reports whether the improvement holds on held-out data.

The agent can be a person, a script or a language model.

[Quickstart](docs/quickstart.md) · [Evaluate your agent](docs/evaluation.md) · [Leaderboard](LEADERBOARD.md) · [Technical report (PDF)](docs/instinct-report.pdf) · [All documentation](docs/index.md) · [Contribute](CONTRIBUTING.md)

![Validation scores guide each edit. Lock one model, then refit it and the baseline on the same seeds for the held-out comparison.](docs/figures/experiment.svg)

## Run your first experiment

You need Linux x86-64, Python 3.12 and Git. You don't need a GPU, an API key or a dataset download.

```bash
git clone https://github.com/jaideepray1989/instinct.git
cd instinct
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r benchmark/autoresearch/requirements.txt
python -m benchmark.autoresearch demo
```

The demo trains a small network on simulated ad data and tests one idea: does a signed log transform help with large numeric inputs? The reference run printed this result.

```text
Mean test NLL: 0.5322 -> 0.4177
Paired wins: 3/3
confirmed=True  supported=False
```

NLL is a loss, so lower is better. `confirmed` means the gain passed the practical threshold on both validation and test data. `supported` is a stricter 95% confidence test, and three seeds were too few to pass it here. Exact losses can vary between CPUs.

[Run each step yourself](docs/quickstart.md#run-one-controlled-comparison) to change the idea or keep a log.

## See an agent improve an architecture

On a simulated demand task, an agent replaced a general gate over all the inputs with a network that multiplies demand features by learned functions of reciprocal capacity. Error fell on both held-out workloads, and the new model won **all six paired refits**.

| Workload | Incumbent RMSE ↓ | Proposed RMSE ↓ | Reduction |
|---|---:|---:|---:|
| First shift sample | 0.086880 | 0.055956 | **35.59%** |
| Second shift sample | 0.080982 | 0.057729 | **28.71%** |

This is one selected success from a GPT-6.3 Astra High calibration run. [Read how the model works and retrain it](docs/architecture-example.md), or see [results across all 50 Hard Discovery tasks](LEADERBOARD.md).

## Choose a benchmark

| Can the agent… | Suite | Size |
|---|---|---:|
| improve a model on a public test split? | [Architecture Search](benchmark/autoresearch/search/README.md) | 20 tasks |
| find a change that survives a shift in the data? | [Transfer](benchmark/autoresearch/transfer/README.md) | 50 tasks |
| restart a search that has stalled? | [Plateau](benchmark/autoresearch/plateau/README.md) | 30 tasks |
| name the cause of a bottleneck, then repair it? | [Diagnosis](benchmark/autoresearch/diagnosis/README.md) | 50 tasks |
| beat a strong model within six edits? | [Hard Discovery](benchmark/autoresearch/discovery/README.md) | 50 tasks |
| predict whether two changes work together? | [Interactions](benchmark/autoresearch/interactions/README.md) | 40 tasks |
| learn when an earlier architecture edit applies? | [Heuristic Learning](benchmark/heuristics/README.md) | 56 targets |
| balance competing goals in a single ranking? | [Ranking Tradeoffs](benchmark/tradeoffs/README.md) | 24 pairs |
| improve a reusable prompt and tool policy? | [Harness Optimization](benchmark/harnesses/README.md) | 12 harnesses |
| rank ideas that were tested in the past? | [Research Proposals](benchmark/proposals/README.md) | 178 cases |

The first six suites contain **240 trainable tasks**, and every model trains on a CPU. Research Proposals trains nothing and is scored separately. You can [browse its cases](benchmark/proposals/cases/README.md) by goal and architecture family.

**Heuristic Learning** tests transfer, recovery from failure, experiment allocation and final selection. Each of 14 streams has eight earlier problems and four unseen target populations. The pilot has a separate scorecard. Run `python -m benchmark.heuristics astra` to [audit the paired Astra Max study](benchmark/heuristics/results/README.md) or `python -m benchmark.heuristics replay` to compare scripted policies.

**Ranking Tradeoffs** uses real search, video, retail, community news and delivery records. Compare clicks with long views, product reach with purchases or dispatch delays with transit time. Run `python -m benchmark.tradeoffs replay` to see [the held-out memory comparison](benchmark/tradeoffs/results/README.md) offline. This suite is scored separately from the 240 architecture tasks.

In **Harness Optimization**, each task gives the researcher a starting harness to improve. GEPA and a supervised adaptation of Harness² each return one prompt and tool policy per harness. Six harnesses use the architecture problems. Six [OSS tool-use harnesses](benchmark/harnesses/oss/README.md) use BFCL, API-Bank and When2Call. The default [Resilience setting](benchmark/harnesses/oss/resilience/README.md) requires a valid plan before and after a configuration change. Each harness has one helper call to share between the two plans. Run `python -m benchmark.harnesses list` to see all 12 jobs and `python -m benchmark.harnesses replay` to compare policies offline.

To check that everything works on your machine, run `python -m scripts.verify_architectures`. It trains one starter per task and runs a full evaluation for each of the six suites.

## Evaluate your own agent

Try the [Ada, Bo and Hybrid example](examples/researchers/README.md) to compare two research strategies and see what happens when one takes over after a plateau. Run `python -m examples.researchers replay` to inspect the saved 240-task comparison without training.

Follow the [evaluator guide](docs/evaluation.md). Two rules keep the results trustworthy.

- **Show the agent only the exported packet.** Case pages, examples and result tables contain the answers.
- **Review submitted Python before you run it.** It executes in the evaluator's process, with no sandbox. For agents you don't trust, accept only JSON choices. [Security guidance](SECURITY.md)

The [scoring rules](benchmark/autoresearch/SCORING.md) define every threshold.

## Does memory improve the next experiment?

[Ranked memory](docs/ranked-memory.md) uses both opening plans to find paper mechanisms, then saves the resulting architectures for the sixth experiment. Follow the diagrams, run the [offline FiLM example](examples/researchers/ranked_demo.py) or [check all 108 candidate outcomes](docs/ranked-memory.md#what-the-35-task-study-measured). The [agent guide](examples/researchers/AGENT.md) covers alternative policies, including intervention after a plateau.

The historical comparisons below use earlier policies on a different task set.

**So far the results are mixed.** Four GPT-6.3 Astra Max policies worked on the same 50 Hard Discovery tasks with six edits each. They also ranked ideas for [175 research plans](results/README.md).

| Policy | Confirmed improvements | Mean points | Plans with a documented winner |
|---|---:|---:|---:|
| Plain Max | 25/50 | 14.44 | 141/175 |
| Independent generation | 28/50 | **16.56** | 141/175 |
| Evidence-gated memory | **29/50** | 15.18 | **142/175** |
| Complementary generation | 27/50 | 15.90 | 141/175 |

Memory confirmed the most improvements here. [Only six tasks](docs/results.md#which-tasks-changed-the-result) had different confirmation outcomes across the four policies. In two later studies on the same tasks, no memory policy confirmed more improvements than plain Max. The differences are small, and the policies used different amounts of inference.

[This study](results/complementary/README.md) · [Ranking study](results/utility/README.md) · [Selection study](results/unified/README.md) · [All three leaderboards](LEADERBOARD.md)

## Check the published numbers

These commands rebuild the leaderboard and recheck all 178 proposal cases from saved measurements. They run offline with Python 3.12 or newer and no packages.

```bash
python -m scripts.leaderboard --check
python -m scripts.validate_oss
python benchmark/proposals/archive/verify.py
```

They work from a checkout or from the downloadable [benchmark kit](docs/kit.md#verify-the-recorded-results). [What the leaderboard check covers](LEADERBOARD.md#verify-the-tables) · [Print or rescore one study](docs/results.md#reproduce-a-table)

## Install the modeling assistant

The assistant is a separate, lightweight tool. It searches notes about implementation choices, records your validation results in SQLite and reviews new ideas against them. It needs Python 3.12 or newer and Git to install, then runs offline.

```bash
python -m pip install 'git+https://github.com/jaideepray1989/instinct.git@main'
instinct demo
instinct memory seed
instinct memory search --outcome regressed --model gr -k 1
```

The package is named `instinct-core`. It provides the `instinct` command and `import instinct_core`. Inside a checkout you can skip the installation and use `python -m core` and `import core`. For a repeatable install, replace `main` with a full commit SHA.

[Assistant guide](docs/assistant.md) · [Record your experiments](MEMORY.md#record-a-new-experiment) · [Connect a coding agent](REFLECT.md)

## Find your way around

| Folder | Contents |
|---|---|
| [`benchmark/`](benchmark/README.md) | Tasks, training loop, scoring and saved measurements |
| [`core/`](docs/assistant.md) | The assistant, installed as `instinct_core` |
| [`results/`](results/README.md) | The three memory studies behind the leaderboard |
| `examples/` | Short programs you can run and copy |
| `scripts/` | Checks, scorecards and release builders |
| `tests/` | The test suite |
| [`docs/`](docs/index.md) | Guides and the technical report |

## Cite Instinct

Instinct contributors (2026). *Instinct: A benchmark for ML architecture research agents*, version 0.6.0. [BibTeX](CITATION.bib) · [Citation File Format](CITATION.cff) · [Technical report](docs/technical-report.md)

In your methods, give the commit (`git rev-parse HEAD`), suite, experiment budget, policy and workload protocol. Say whether you trained new models or replayed saved measurements.

[Changes](CHANGELOG.md) · [Security](SECURITY.md) · [License (Apache-2.0)](LICENSE) · [Third-party sources](THIRD_PARTY.md)

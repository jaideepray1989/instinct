# Instinct

[![Tests and packaging](https://github.com/jaideepray1989/Instinct/actions/workflows/test.yml/badge.svg)](https://github.com/jaideepray1989/Instinct/actions/workflows/test.yml)
[![CPU experiments](https://github.com/jaideepray1989/Instinct/actions/workflows/autoresearch.yml/badge.svg)](https://github.com/jaideepray1989/Instinct/actions/workflows/autoresearch.yml)
[![Code license](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

**Measure how well a research agent improves ML architectures under a fixed experiment budget.** Give it a task and validation feedback. Lock its choice, retrain it against a baseline on matched seeds, and inspect where the change holds up.

**Use the [`stable` branch](https://github.com/jaideepray1989/instinct/tree/stable) for benchmark runs.** The [renamed assistant](#install-the-modeling-assistant) below uses `main`. For reproducible results, record the commit with `git rev-parse HEAD`.

[Quickstart](docs/quickstart.md) · [Leaderboard](LEADERBOARD.md) · [Technical report (PDF)](docs/instinct-report.pdf) · [Documentation](docs/index.md) · [Evaluate your agent](docs/evaluation.md) · [Contribute](CONTRIBUTING.md)

## See an agent improve an architecture

On a simulated demand task, an agent replaced a general panel gate with a network that multiplies demand features by learned functions of reciprocal capacity. It cut error on both held-out workloads, winning **six of six paired refits**.

| Workload | Incumbent RMSE ↓ | Proposed RMSE ↓ | Reduction |
|---|---:|---:|---:|
| First shift sample | 0.086880 | 0.055956 | **35.59%** |
| Second shift sample | 0.080982 | 0.057729 | **28.71%** |

[Inspect the model and rerun validation](docs/architecture-example.md). This selected example comes from a two-proposal Astra High calibration. The [six-edit Astra Max comparisons](LEADERBOARD.md) cover all 50 Hard Discovery tasks.

## Run your first experiment

The [benchmark kit](docs/kit.md) and source checkout both support all **240 trainable tasks**. The separate [Research Proposals catalog](benchmark/proposals/cases/README.md) contains 178 historical cases. You can run the examples locally without downloading model weights, issue text or recommendation datasets.

On Linux x86-64 with Python 3.12, run the following in Bash. The demo trains a small neural network on a simulated ad conversion task. It needs a CPU and no model API key.

```bash
git clone --branch stable --single-branch --no-tags https://github.com/jaideepray1989/instinct.git
cd instinct
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r benchmark/autoresearch/requirements.txt
python -m benchmark.autoresearch demo
```

Can a signed log transform stabilize large numeric features while keeping the network width fixed? In the reference run the mean test loss fell from **0.8816 to 0.4590**.

```text
Mean test NLL: 0.8816 -> 0.4590
Paired wins: 3/3
confirmed=True  supported=False
```

In this run the change passed the practical threshold. The stricter confidence test remained inconclusive. Exact losses can vary across CPUs, especially for the raw features. Add `--out .grove/score.json` to save the seed scores, or [run each step yourself](docs/quickstart.md#run-one-controlled-comparison).

## Choose an evaluation

The [four research categories](benchmark/README.md) cover architecture search, diagnosis, discovery and interactions. Search has three suites for fresh, shifted and stalled tasks. Run `python -m scripts.verify_architectures` in the CPU environment to check all six suites and train one starter per task.

| Goal | Track | What the agent does |
|---|---|---|
| Test a model change on a public split | [Architecture Search](benchmark/autoresearch/search/README.md) · 20 tasks | Propose an edit and train it |
| Handle a shifted workload | [Transfer](benchmark/autoresearch/transfer/README.md) · 50 | Generalize to a private sample |
| Break a stalled search | [Plateau](benchmark/autoresearch/plateau/README.md) · 30 | Continue from four earlier trials |
| Identify a bottleneck | [Diagnosis](benchmark/autoresearch/diagnosis/README.md) · 50 | Commit to a cause and test a repair |
| Beat a strong incumbent | [Hard Discovery](benchmark/autoresearch/discovery/README.md) · 50 | Use six edits and pass two private workloads |
| Predict whether changes work together | [Interactions](benchmark/autoresearch/interactions/README.md) · 40 | Predict the effect and test a 2×2 ablation |
| Rank ideas from historical evidence | [Research Proposals](benchmark/proposals/README.md) · 178 cases | Compare proposals to documented interventions |

The six [AutoResearch suites](benchmark/autoresearch/README.md) contain **240 trainable tasks**. Research Proposals is scored separately. [Browse historical cases](benchmark/proposals/cases/README.md) by quality, performance and architecture family.

**For blind evaluation**, give participants only exported packets or proposal prompts. Case pages, examples and result tables disclose outcomes. Keep test workloads separate. [Evaluator guide](docs/evaluation.md) · [Scoring rules](benchmark/autoresearch/SCORING.md) · [Running reviewed code](SECURITY.md)

## Does memory improve the next experiment?

We compared four GPT-6.3 Astra Max policies on the same 50 Hard Discovery tasks and [175 retained research plans](results/README.md). Every policy used six edits per task and kept the first five proposals in order.

| Policy | Confirmed improvements | Mean points | Plans with a documented winner |
|---|---:|---:|---:|
| Plain Max | 25/50 | 14.44 | 141/175 |
| Independent generation | 28/50 | **16.56** | 141/175 |
| Existing evidence-gated memory | **29/50** | 15.18 | **142/175** |
| Complementary generation | 27/50 | 15.90 | 141/175 |

Complementary generation beat plain Max on two tasks and lost none. The paired 95% interval for the difference spans 0 to 10 percentage points. The comparison reuses frozen controls and gives the policies different amounts of inference. [Methods, per-case measurements and limitations](results/complementary/README.md)

A separate [six-policy ranking study](results/utility/README.md) held the Astra Max experiment generators fixed and varied how memory chose the next edit. Across five orders of 50 tasks, plain Max confirmed 56.0%, the evidence gate 55.6% and all four utility variants 55.2%. The [learning curve](results/utility/learning-curve.svg) shows no gain over shuffled utility. [Try the optional ranker](benchmark/combined/UTILITY.md).

In the [unified selection comparison](results/unified/README.md), we scored the draft and its replacement together. The uncertainty rule averaged 29.2 confirmations per 50 tasks against 30 for plain Max on two fresh test workloads. A single outlier-rejection task accounted for the difference. The [learning curve](results/unified/learning-curve.svg) shows how the gap varied as the ledger grew.

From the root of a checkout or the [extracted benchmark kit](docs/kit.md#verify-the-recorded-results), verify all three [leaderboard tables](LEADERBOARD.md#verify-the-tables) and both proposal collections (106 OSS cases and 72 original cases). These commands run offline with Python 3.10+ and the standard library.

```bash
python -m scripts.leaderboard --check
python -m scripts.validate_oss
python benchmark/proposals/archive/verify.py
```

[Print individual scorecards or verify the saved paired refits](docs/results.md#reproduce-a-table).

## Install the modeling assistant

Use the lightweight package to search implementation evidence, record validation outcomes in SQLite and review new ideas. From a fresh Python 3.10+ environment with Git installed, run

```bash
python -m pip install 'git+https://github.com/jaideepray1989/instinct.git@main'
instinct demo
instinct memory seed
instinct memory search --outcome regressed --model gr -k 1
```

The `instinct-core` distribution provides the `instinct` command and `import instinct_core`. From this checkout or the extracted kit, use `python -m core demo` and `import core` without installing the package.

The assistant runs offline after installation. The training suites and proposal evaluator run from a checkout or the extracted benchmark kit. For repeatable installs, replace `main` with a full commit SHA. [Assistant guide](docs/assistant.md) · [Python API](MEMORY.md#record-a-new-experiment) · [Connect an agent](REFLECT.md) · [Complementary generation](benchmark/combined/COMPLEMENTARY.md)

## Cite Instinct

Instinct contributors (2026). *Instinct: A benchmark for ML architecture research agents*, version 0.6.0. [BibTeX](CITATION.bib) · [Citation File Format](CITATION.cff) · [Technical report and sources](docs/technical-report.md)

Include the Git revision, suite, experiment budget, policy and workload protocol. Distinguish new training runs from replays of archived measurements.

## Project

[Development and tests](CONTRIBUTING.md) · [Security](SECURITY.md) · [Changes](CHANGELOG.md) · [Citation](CITATION.cff) · [Code license (Apache-2.0)](LICENSE) · [Third-party sources](THIRD_PARTY.md)

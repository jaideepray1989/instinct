# Instinct benchmark kit

Use six model edits to beat a strong incumbent in [Hard Discovery](../benchmark/autoresearch/discovery/README.md), or start with the smaller CPU demo below. The [leaderboard](../LEADERBOARD.md) compares policies on the same tasks within each study. The [technical report](technical-report.md) traces the findings to individual decisions and measurements.

**This is the evaluator’s copy.** It contains worked solutions, recorded scores and answer keys. Give a blind participant only an exported task packet or an individual [OSS prompt](../benchmark/proposals/oss/data/cases.jsonl). Keep test workloads and session files separate. Read the [security guidance](../SECURITY.md) before running a submission.

## Verify the recorded results

Extract the ZIP and open a terminal in the directory containing `REVISION`. On Linux, `sha256sum -c --quiet SHA256SUMS` checks the extracted files. Compare the ZIP’s digest against the separately published checksum to verify the download.

Run these offline checks with Python 3.10 or newer. They use the standard library and require no API key.

```bash
python -m scripts.leaderboard --check
python -m scripts.validate_oss
```

The first command rebuilds three tables from recorded measurements. The second checks the four saved data files and recomputes the winners, effects and paired support for **106 OSS cases**, including checks on 318 calibration items. See the [catalog with winners](../benchmark/proposals/oss/catalog.md), or print it with `python -m scripts.validate_oss --catalog`. Generating new proposals with a provider or rebuilding the underlying OSS experiments requires the full research checkout.

## Train and score a model

Use Bash on Linux x86-64 with Python 3.12. Installing the pinned CPU dependencies needs network access or a local mirror. Training runs locally.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r benchmark/autoresearch/requirements.txt
python -m benchmark.autoresearch demo
```

The demo trains a conversion model with raw inputs and with a signed log transform. Look for the paired test wins and mean loss. Then follow the [demand prediction example](architecture-example.md) to inspect four model definitions, rerun their validation fits and replay the held-out comparison. To evaluate an agent, use the [Transfer walkthrough](evaluation.md#run-a-blind-transfer-trial).

The [six suites](../benchmark/autoresearch/README.md) contain **240 task definitions**. You can run **238** with the kit. Two tasks, `search.dnn.support-search` and `interactions.dnn.playbook-scale`, rely on a retrieval index available only in the research checkout. The task list flags both and private pack creation skips the latter. Use `python -m benchmark.autoresearch list` to see the full list.

The full checkout is also required for developer tests and for any batch that includes one of the two retrieval tasks. This includes the complete `control` run, `baselines --suite search` and `validate_research`. You can still run a comparison on a single available task, for example `python -m benchmark.autoresearch.baselines --task search.dnn.ad-fields --out .grove/ad-baselines`.

## Check the paired scores

With the CPU dependencies installed, check the selected models against the recorded validation results and paired refits. These commands reuse measurements without training or calling a model provider.

```bash
python -m scripts.unified_scorecard --verify
python -m scripts.utility_scorecard --verify
python -m scripts.scorecard --verify
```

## Scope and citation

The kit includes the [report PDF](instinct-report.pdf), the architecture evaluator, the OSS measurements and the scoring helpers. Historical plan tables include case IDs and match indicators for the original 200-plan comparisons. The smaller OSS collection is a separate set of 106 cases. This ZIP excludes the imported proposal collections, retrieval assets, movie datasets, private test workloads and installable assistant. Links to additional material on GitHub require network access.

Use [BibTeX](../CITATION.bib) or [CITATION.cff](../CITATION.cff) and include the commit from `REVISION`, task IDs and evaluation protocol. See the [license](../LICENSE) and [source inventory](../THIRD_PARTY.md) for reuse terms.

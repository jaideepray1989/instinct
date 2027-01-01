# Contributing to Instinct

Useful changes come in all sizes: a failing example, a corrected citation, a new baseline, or a task that separates two research strategies. Say what a reader can check once your change is in. For a new suite or a scoring change, first describe the research question and how existing results could change.

## Share a benchmark result

Start with the [paired evaluation guide](docs/benchmark.md) and the [result template](.github/ISSUE_TEMPLATE/result.md). Include a reproducible control, disclose reuse and failures, and share only the reviewed numerical export. For a blind test, the evaluator keeps the checkout, pack directories and raw logs private. Maintain the distinction between task success and confirmed model improvement.

## Find your way around

| Folder | What is inside |
|---|---|
| `benchmark/autoresearch/` | The six trainable suites, the training loop and the scorer |
| `benchmark/heuristics/` | Four research decisions on 56 held-out target populations |
| `benchmark/proposals/` | The 178 research proposal cases and their evaluators |
| `benchmark/combined/` | Memory policies and the reflection study |
| `benchmark/paper_memory/` | Paper notes and the paper-only study |
| `core/` | The assistant: search, experiment ledger and review |
| `results/` | Saved measurements for the three historical memory studies |
| `examples/` | Short programs that use the Python API |
| `scripts/` | Checks, scorecards and release builders |
| `tests/` | The test suite |
| `docs/` | Guides, the technical report and the offline manual |

The [package configuration](pyproject.toml) installs `core/` as `instinct_core` and adds the `instinct` command. In a checkout, use `import core` and `python -m core`. Files inside `core/` import each other with relative imports, so both names work.

## Set up a development checkout

Use Python 3.12 on Linux to work on the whole project. The assistant and the checks that need no packages also run on Python 3.12 or newer.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
python scripts/check_docs.py
python -m scripts.leaderboard --check
```

Tests that need PyTorch are skipped until you install the CPU packages. This block installs them, runs every test and rescores the saved measurements.

```bash
python -m pip install -r benchmark/autoresearch/requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m benchmark.autoresearch.report --check
python -m benchmark.combined.report --check
python -m scripts.scorecard --verify
python -m scripts.utility_scorecard --verify
python -m scripts.unified_scorecard --verify
python -m benchmark replay --require-all --verify
```

If you changed the proposal cases, run these too. Add new data only if you can verify its source and document the right to share it.

```bash
python benchmark/proposals/oss/bench.py validate
python benchmark/proposals/archive/verify.py
python benchmark/proposals/pages.py --check
```

### Pages you shouldn't edit by hand

`python -m benchmark.autoresearch.catalog` compares the committed catalog to the evaluator. For a protocol change, regenerate with `--write`, review every changed fingerprint and obtain compatible measurements. Keep historical data tied to its original protocol. A change to training or scoring can invalidate comparisons.

Scripts write these pages from saved data. Change the source, rebuild the page and review the diff.

| Page | Rebuild it with |
|---|---|
| Tables in `LEADERBOARD.md` | `python -m scripts.leaderboard --write` |
| Suite and task pages in `benchmark/autoresearch/` | `python -m benchmark.autoresearch.report` |
| `benchmark/proposals/cases/` | `python benchmark/proposals/pages.py` |
| `benchmark/combined/RESULTS.md` | `python -m benchmark.combined.report` |
| `PAPERS.md` and `RESULTS.md` in `benchmark/paper_memory/` | `python -m benchmark.paper_memory.report` |

The [leaderboard check](scripts/leaderboard.py) rebuilds the architecture tables from the full result and compares the three historical scorecards with their published summaries. If it reports `Stale LEADERBOARD.md`, rebuild the tables. That refreshes the tables only, not the summaries.

### Adding or removing a file

Every committed file must be on the reviewed list in [`scripts/release_kit.py`](scripts/release_kit.py). CI fails if one is missing from it. After you commit, check with:

```bash
python -m scripts.check_public
```

## Add a benchmark case

1. **Pick one decision.** Choose one architecture decision and a fixed input format. Write down a hypothesis that could turn out wrong, another explanation, and what failure would look like.
2. **Build a trainable task** from a related [task definition](benchmark/autoresearch/spec.py) and [suite implementation](benchmark/autoresearch/engine.py). Separate the source groups before you sample examples. Document licenses, simulation assumptions, metric direction, resource limits and what participants receive.
3. **Test it.** Run the starter, a relevant control, a valid edit and an invalid or duplicate edit. Check that data generation is repeatable, output shapes are right, splits stay separate and locks hold. For a private suite, [use fresh packs](docs/evaluation.md) and keep the test data sealed.
4. **For a historical proposal case,** include paired measurements, a source revision and clear matching rules for the judge. Keep the evidence apart from what the proposer sees. [What validation checks](benchmark/proposals/oss/README.md#what-validation-establishes)
5. **Update everything together:** the case page, index, counts, tests and changelog. Report negative and inconclusive results. Say whether old sessions can still be scored, and keep past reports reproducible.

## Submit a change

Create a branch and open a pull request with the smallest reproducible example, your tests and what you saw. Explain any score changes task by task.

Contribute only code and data you have the right to share under the [license](LICENSE) and [upstream terms](THIRD_PARTY.md). Leave out personal data, private packs, credentials, local ledgers and build folders.

If a check says **Action required**, it hasn't started yet. A maintainer has to [start it](docs/github-settings.md#when-a-check-says-action-required).

Judge ideas on their evidence, and keep feedback specific, respectful and useful. Report security problems [privately](SECURITY.md). For documentation or packaging changes, see the [release checks](docs/release.md).

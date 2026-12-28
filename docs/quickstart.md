# Quickstart

Use `main` for the renamed assistant and the [`stable` branch](https://github.com/jaideepray1989/instinct/tree/stable) for the architecture benchmarks. Both examples run offline after installation and need no API key.

| Goal | Environment | What you get |
|---|---|---|
| [Try the assistant](#try-the-assistant) | Python 3.10+ and Git | A retrieval decision and supporting code references |
| [Train and score a model](#train-and-score-a-model) | Linux x86-64, Python 3.12, Git and a CPU | A validation log, a locked choice and three paired test scores |

These commands use Bash. After installation, run `instinct` or `python -m instinct_core` and import `instinct_core` in Python. From the root of this checkout, use `python -m core` and `import core` without installing anything.

## From a downloaded bundle

For the [benchmark kit](kit.md), extract the ZIP and change into the directory containing `REVISION`. Run `python -m scripts.leaderboard --check` with Python 3.10+ for an offline replay. The kit includes all 240 trainable tasks, 178 proposal cases and the assistant source. Skip the clone step below. To install the assistant from the kit run `python -m pip install .`.

### Offline evaluator bundle

For the full evaluator bundle, extract the ZIP, open `START.html` for the offline guide and run commands from the directory containing `pyproject.toml`. You can verify the study immediately with `python -m scripts.scorecard`. For the assistant, create a fresh environment and install the included wheel locally.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --no-index dist/*.whl
instinct demo
```

For training, skip the Git clone and directory change below. The CPU dependency installation requires network access or a local mirror. Treat this bundle as evaluator material because it contains measured outcomes.

## Try the assistant

With repository access, install directly from GitHub. If you already have a source checkout, use `python -m pip install .` from its root in place of the Git URL below.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'git+https://github.com/jaideepray1989/instinct.git@main'
instinct --version
instinct demo
instinct ask sequence "How does learning rate warmup work?" -k 1
```

The demo checks whether adding a topic on sequence leakage helps on four held-out tutorial questions. Run `instinct benchmark` to exercise both local catalogs. These examples illustrate retrieval and abstention. [Search your own repository](assistant.md#harvest-another-repository) · [Record and query experiments](../MEMORY.md)

## Train and score a model

Use a fresh shell. The benchmark code and datasets live in the checkout. Run the following from its root after cloning. The [pinned CPU environment](../benchmark/autoresearch/requirements.txt) includes a CPU build of PyTorch.

```bash
git clone --branch stable --single-branch --no-tags https://github.com/jaideepray1989/instinct.git
cd instinct
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r benchmark/autoresearch/requirements.txt
python -m benchmark.autoresearch suites
```

You should see six suites. Use the **Architecture Search** suite for a local run with a public test split. In [`search.dnn.ad-fields`](../benchmark/autoresearch/search/quality/dnn/ad-fields.md), a neural network predicts conversion after a click. Large numeric fields can dominate the other inputs. Does a signed log transform help if the network width stays fixed?

For the fastest path, run the entire comparison in one command.

```bash
python -m benchmark.autoresearch demo
```

In one run, trial 2 won validation and reduced mean test NLL from 0.8816 to 0.4590. The raw input model is sensitive to numerical differences across CPUs. Another runner measured 1.3718 for the baseline with the same seeds. Compare models on the same machine and use your own score file to assess the gain. Add `--out .grove/demo-score.json` to save a new score file.

### Run one controlled comparison

To keep a session log or change the hypothesis, use the individual commands below instead. Keep the same shell for the remaining steps. Each run has its own directory so you can repeat the example without overwriting results.

```bash
mkdir -p .grove
run=$(mktemp -d .grove/ad.XXXXXXXX)
echo "$run"
python -m benchmark.autoresearch start search.dnn.ad-fields "$run/session.json"
python -m benchmark.autoresearch trial "$run/session.json" \
  --hypothesis 'A signed log transform should stabilize the large numeric fields.' \
  --config '{"features":"log","width":"32"}'
```

Trial 1 measures the unmodified starter. Trial 2 changes only the feature transform. Each trial trains on two seeds. In the reference environment the mean validation negative log likelihood (NLL) falls from about 0.847 to 0.470. Lower is better.

### Freeze the choice and inspect the results

The default lock selects the best eligible validation trial. Locking ends the search. The evaluator then retrains the selected model and the starter on three matching seeds.

```bash
python -m benchmark.autoresearch lock "$run/session.json"
python -m benchmark.autoresearch score "$run/session.json" --out "$run/score.json"
python - "$run/score.json" <<'PY'
import json, statistics, sys
with open(sys.argv[1]) as f:
    result = json.load(f)
for key in ("baseline", "final"):
    print(key, round(statistics.mean(result[key]), 4))
for key in ("quality_wins", "confirmed", "supported"):
    print(key, result["assessment"][key])
PY
```

| Field | Example output | Interpretation |
|---|---:|---|
| `baseline` | 0.8816 | Mean test NLL of the starter |
| `final` | 0.459 | Mean test NLL of trial 2 |
| `quality_wins` | 3 | Trial 2 improved all three paired refits |
| `confirmed` | True | The improvement cleared the practical threshold on validation and test, with a majority of paired wins |
| `supported` | False | The lower end of the 95% paired interval fell below the practical threshold |

Why can both flags be right? One seed improved far more than the others. With only three pairs, the estimated interval for the NLL reduction spans roughly −0.74 to +1.59. This run shows a practical improvement on a small simulated task. [Scoring and uncertainty](../benchmark/autoresearch/SCORING.md) explains the limits.

### Inspect a memory decision

```bash
python -m benchmark.combined.discovery --task discovery.dnn.compatibility
```

This replays a different, archived search using validation records. At a stall the reviewer finds two paper references and 12 related comparisons, including three wins, three regressions and six mixed outcomes. The command uses an in-memory database and runs no submitted model code. [Trace the individual trials or save a ledger](../benchmark/combined/EXPERIENCE.md).

## Troubleshooting

| Symptom | Action |
|---|---|
| `instinct` is missing from the shell | Activate the environment used for installation. Try `python -m instinct_core --help` or follow the [upgrade instructions](assistant.md#upgrading-an-existing-installation). |
| Python cannot import `benchmark.autoresearch` or find a paper graph | Switch to the checkout root containing `benchmark/` and `pyproject.toml`. The assistant wheel alone covers only the first path. |
| pip cannot find a matching CPU wheel | Check `python --version` and `uname -m`. Use Python 3.12 on Linux x86-64 with access to the PyTorch CPU index for installation. |
| A session is already locked or the evaluation file exists | Retain the original files. Restart at the `mktemp` step to compare a different proposal. |
| A submitted trial fails | Inspect its `error` in the session. Supply every axis, including unchanged values, exactly as listed by `python -m benchmark.autoresearch show search.dnn.ad-fields`. Invalid or duplicate submissions consume a slot. |

**Next** · [Evaluate your own research agent on private workloads](evaluation.md) · [Browse the six suites](../benchmark/autoresearch/README.md) · [Try a proposal without training](../benchmark/proposals/README.md)

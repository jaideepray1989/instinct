# Quickstart

Pick a starting point. These examples run offline after installation and need no API key.

| I want to… | I need | I get |
|---|---|---|
| [Replay the paired benchmark](benchmark.md) | A checkout and Python 3.12 or newer | Successes, uncertainty and measured gains by suite and architecture family |
| [Train and score a model](#train-and-score-a-model) | Linux x86-64, Python 3.12, Git and a CPU | A validation log, a locked choice and three paired test scores |
| [Try the assistant](#try-the-assistant) | Python 3.12 or newer and Git | Answers linked to code, and a ledger for your own experiments |

The commands use Bash. If you have a ZIP instead of a clone, read [From a downloaded bundle](#from-a-downloaded-bundle) first.

## Train and score a model

Clone the repository, install the [pinned packages](../benchmark/autoresearch/requirements.txt) and run the demo. The packages include a CPU build of PyTorch.

```bash
git clone --branch main --depth 1 --no-tags https://github.com/jaideepray1989/instinct.git
cd instinct
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r benchmark/autoresearch/requirements.txt
python -m benchmark.autoresearch demo
```

The demo trains a small network that predicts whether an ad click leads to a conversion. The data is simulated. Some numeric inputs are far larger than the others, so the demo asks whether a signed log transform helps when the network width stays the same.

```text
search.dnn.ad-fields | Raw vs signed log features | Width 32
Selected trial 2 by validation NLL (lower is better)
Mean test NLL: 0.5322 -> 0.4177
Paired wins: 3/3
confirmed=True  supported=False
```

The untransformed model is sensitive to small numerical differences between CPUs, so your losses may differ. Compare models on the same machine. Add `--out .grove/demo-score.json` to save the scores.

### Run one controlled comparison

This is the same experiment, one step at a time. Use it to change the idea or keep a session log. Stay in the same shell throughout, because later commands reuse `$run`.

```bash
mkdir -p .grove
run=$(mktemp -d .grove/ad.XXXXXXXX)
echo "$run"
python -m benchmark.autoresearch start search.dnn.ad-fields "$run/session.json"
python -m benchmark.autoresearch trial "$run/session.json" \
  --hypothesis 'A signed log transform should stabilize the large numeric fields.' \
  --config '{"features":"log","width":"32"}'
```

`start` trains the unmodified model as trial 1. `trial` trains your change as trial 2. Each trial uses two seeds. In the reference run, mean validation loss fell from about 0.636 to 0.458.

To see which settings you can change, run `python -m benchmark.autoresearch show search.dnn.ad-fields`. You have eight trials in total, including the starter.

### Lock the choice and read the result

Locking ends the search and picks the best eligible validation trial. Scoring then retrains that model and the starter on three matching seeds.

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

| Field | Example | Meaning |
|---|---:|---|
| `baseline` | 0.5322 | Mean test loss of the starter |
| `final` | 0.4177 | Mean test loss of your change |
| `quality_wins` | 3 | How many of the three paired refits improved |
| `confirmed` | True | The gain passed the practical threshold on validation and test, and most pairs improved |
| `supported` | False | The lower end of the 95% interval did not pass that threshold |

Why do the last two disagree? All three refits favored the signed log model, but one gain was less than half the size of the other two. The chart shows the scores from this comparison.

[![The three reductions in test NLL were 0.139, 0.062 and 0.143. Their mean of 0.115 exceeds the 0.005 threshold, but the 95% interval extends from 0.001 to 0.228.](figures/paired-gains.svg)](figures/paired-gains.svg)

For this task, the [scoring rules](../benchmark/autoresearch/SCORING.md) require a 1% reduction in loss. That's about 0.005 on the test set. The mean gain clears that threshold, but the lower end of the 95% interval falls just below it. That's why the scorer reports `confirmed=True` and `supported=False`.

The score file also has a `reference` block. Its `share` compares your gain with the [best design on the menu](../benchmark/autoresearch/SCORING.md#share-of-the-reference-gain), where 1 means you got all of it.

**Next:** [evaluate your own agent on private data](evaluation.md), [browse the six suites](../benchmark/autoresearch/README.md) or [follow a larger improvement step by step](architecture-example.md).

## Try the assistant

The assistant searches notes about implementation choices and records experiments. It doesn't need the benchmark packages. Install it in a fresh environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'git+https://github.com/jaideepray1989/instinct.git@main'
instinct --version
instinct demo
instinct ask sequence "How does learning rate warmup work?" -k 1
```

The demo proposes a new topic about sequence leakage and checks whether it helps search. Lexical search goes from three to four complete answers on four questions kept aside for the test, so the topic is accepted. The last command prints the best matching note, a check to run and the lines of code behind it.

| You are… | Command | Python import |
|---|---|---|
| Using the installed package | `instinct` or `python -m instinct_core` | `import instinct_core` |
| Inside a checkout, nothing installed | `python -m core` | `import core` |

**Next:** [search your own code](assistant.md#harvest-another-repository) or [record your own experiments](../MEMORY.md).

## From a downloaded bundle

There are two ZIP files. Both contain the source, all 240 trainable tasks, the 178 proposal cases and the assistant. **Both also contain the answers**, so never give either one to an agent you're testing.

The [benchmark kit](kit.md) is the smaller one. Extract it, open the folder that contains `REVISION` and check the results with Python 3.12 or newer.

```bash
python -m scripts.leaderboard --check
```

To train models, follow [Train and score a model](#train-and-score-a-model) from this folder and skip `git clone` and `cd`. To install the assistant, run `python -m pip install .`.

### Offline evaluator bundle

The larger bundle adds a searchable manual and a prebuilt package. Extract it and open `START.html` in a browser. Run commands from the folder that contains `pyproject.toml`. Start by checking the results with `python -m scripts.scorecard`.

The assistant installs without a network connection.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --no-index dist/*.whl
instinct demo
```

Training needs the CPU packages, so that installation needs network access or a local mirror.

## Troubleshooting

| Problem | What to do |
|---|---|
| `git pull` says it couldn't find `refs/heads/stable` | The `stable` branch is gone and everything is on `main`. Run `git remote set-branches origin main`, `git fetch origin` and `git switch main`. |
| pip can't find a matching PyTorch package | Check `python --version` and `uname -m`. You need Python 3.12 on Linux x86-64 and access to the PyTorch CPU package index. |
| Python can't import `benchmark` or `scripts` | Run the command from the checkout root, the folder with `benchmark/` and `pyproject.toml`. The installed package contains only the assistant. |
| `instinct` isn't found | Activate the environment you installed it in, or try `python -m instinct_core --help`. If you used the older `modelgrove` command, see the [upgrade notes](assistant.md#upgrading-an-existing-installation). |
| The session is locked or the score file exists | Keep the old files and start again from the `mktemp` step. |
| A trial fails | Read its `error` in the session file. Supply every setting listed by `show`, including the ones you didn't change. Invalid and duplicate trials still use up a slot. |

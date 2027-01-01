# Instinct benchmark kit

The kit is a ZIP file with everything you need to run and check Instinct offline: the [six CPU suites](../benchmark/autoresearch/README.md), [178 proposal cases](../benchmark/proposals/README.md), [research memory](../benchmark/combined/README.md), [leaderboard](../LEADERBOARD.md), [technical report](instinct-report.pdf), source and tests.

The [paired evaluator](benchmark.md) includes the 240-task catalog, a 12-task sample, an editable researcher and two rounds of measured outcomes. [Heuristic Learning](../benchmark/heuristics/README.md) and [Ranking Tradeoffs](../benchmark/tradeoffs/README.md) have their own scorecards.

It also includes [12 harness optimization tasks](../benchmark/harnesses/README.md), their fitted policies and the measurements for offline scoring.

**The kit contains the answers.** Keep it on the evaluator's side and give participants only their [exported packets](evaluation.md).

## Get the kit

Use the kit from a passing run on `main` for sharing and evaluation. The kit contains only the reviewed files for that commit, plus `REVISION` and `SHA256SUMS`. Older Git history includes [retired data and evaluator records](release.md#history-and-distribution-scope) outside the current distribution. Third-party content retains its [own terms](../THIRD_PARTY.md).

Build it from a checkout with Python 3.12 or newer and Git.

```bash
python -m scripts.release_kit --output dist/kit
```

The builder packages the last commit, so uncommitted edits are left out. It prints the checksum and path of the ZIP, and it won't overwrite an existing one.

You can also download a kit from GitHub. Open a passing **Verify Instinct** run for the commit you want in the [Actions tab](https://github.com/jaideepray1989/instinct/actions/workflows/test.yml) and look for `instinct-benchmark-kit` under Artifacts. You need to be signed in.

## Verify the recorded results

If the ZIP came with a separate checksum, compare it first. Then extract the ZIP, open the folder that contains `REVISION` and run these offline with Python 3.12 or newer.

```bash
sha256sum -c --quiet SHA256SUMS
python -m benchmark replay --require-all --html instinct.html
python -m scripts.leaderboard --check
python -m benchmark.harnesses replay
python -m scripts.validate_oss
python benchmark/proposals/archive/verify.py
```

Open `instinct.html` to explore the results offline. The commands check every file, rebuild the leaderboard and cover the 72 [original cases](../benchmark/proposals/archive/original/README.md), the 106 [OSS cases](../benchmark/proposals/oss/README.md) and all 534 calibration items. No credentials are needed. The memory studies use the [175 cases](../results/README.md) that have recorded outcomes.

## Train and score a model

You need Bash, Linux x86-64, Python 3.12 and a network connection to install the packages. Everything runs locally after that.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r benchmark/autoresearch/requirements.txt
python -m benchmark.autoresearch demo
python -m examples.architecture_example --train
python -m scripts.verify_architectures
```

The last command trains one starter and exports a packet for each of the **240** trainable tasks. It then runs one full evaluation per suite, including two private packs for Hard Discovery. Allow a few minutes. You don't need pretrained weights, an API key or a private dataset.

## Check the paired scores

With the same environment, recheck the saved refits behind each study.

```bash
python -m benchmark replay --require-all --verify
python -m scripts.unified_scorecard --verify
python -m scripts.utility_scorecard --verify
python -m scripts.scorecard --verify
```

These reuse saved scores. To retrain models yourself, follow the [worked example](architecture-example.md). To install the optional assistant, run `python -m pip install .` from the extracted folder.

[Quickstart](quickstart.md) · [Citation](../CITATION.cff) · [Source terms](../THIRD_PARTY.md)

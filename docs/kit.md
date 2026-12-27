# Instinct benchmark kit

The kit contains the [six CPU suites](../benchmark/autoresearch/README.md), [178 historical proposal cases](../benchmark/proposals/README.md), [research memory](../benchmark/combined/README.md), [technical report](instinct-report.pdf), source, tests and the [leaderboard](../LEADERBOARD.md). Use this copy for evaluation. It contains the answers. For a blind run, give participants only their [exported packets](evaluation.md) and keep evaluator data separate.

## Verify the recorded results

Extract the ZIP and open the directory containing `REVISION`. Compare the download digest against the separately supplied checksums. Verify the extracted files and rebuild the tables offline with Python 3.10 or newer.

```bash
sha256sum -c --quiet SHA256SUMS
python -m scripts.leaderboard --check
python -m scripts.validate_oss
python benchmark/proposals/archive/verify.py
```

The checks cover 72 [credited cases](../benchmark/proposals/archive/original/README.md), 106 [OSS cases](../benchmark/proposals/oss/README.md) and all 534 calibration items. For the policy studies, [175 of those cases](../results/README.md) have recorded outcomes. The proposal evaluator needs no credentials for offline replay.

## Train and score a model

Use Bash, Linux x86-64 and Python 3.12 with network access for dependency installation. The benchmark runs locally after installation.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r benchmark/autoresearch/requirements.txt
python -m benchmark.autoresearch demo
python -m examples.architecture_example --train
python -m scripts.verify_architectures
```

The last command runs a validation fit and packet export for each of the **240** trainable tasks. It also checks six complete evaluation paths, including two private packs for Hard Discovery. Allow a few minutes. No search archive, pretrained weights, API key or private dataset is required.

## Check the paired scores

```bash
python -m scripts.unified_scorecard --verify
python -m scripts.utility_scorecard --verify
python -m scripts.scorecard --verify
```

The above commands reuse saved paired scores. Follow the [worked example](architecture-example.md) for a comparison between public training and held-out replay. To install the optional assistant, run `python -m pip install .` from the extracted root. See the [quickstart](quickstart.md), [citation](../CITATION.cff) and [source terms](../THIRD_PARTY.md).

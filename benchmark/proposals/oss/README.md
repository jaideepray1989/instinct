# Research Proposals · OSS experiments

**106 engineering decisions, 227 measured alternatives, 1,493 observations.** Each case has a baseline, two or three tested changes and a unique mean winner. The unit is a decision in open-source software. Multiple cases use the same libraries, repositories and datasets.

[All case pages](../cases/README.md) · [Blind cases](data/cases.jsonl) · [Catalog with winners](catalog.md) · [Measurements](data/measurements.jsonl) · [Answer key](data/answers.jsonl) · [Judge calibration](data/judge_gold.jsonl) · [Release record](data/release.json)

| Area | Cases | Evidence |
|---|---:|---|
| [Recommendation and search](experiments/ranking.py) | 26 | Six comparisons replay validation logs by seed, seven evaluate code retrieval across five repositories, and thirteen simulate ranking problems. |
| [Tabular modeling](experiments/tabular.py) | 24 | Eleven use bundled Wine, Iris, Breast Cancer and Diabetes data, sometimes with controlled perturbations. Thirteen simulate structured prediction tasks. |
| [Vision and representation learning](experiments/vision.py) | 27 | Fifteen use the optical digits data. Twelve simulate imaging and clustering problems. |
| [Code modeling](experiments/code.py) | 10 | Three file-level folds over 30 scikit-learn source modules, with disjoint files for training and evaluation. |
| [CPU performance](experiments/runtime.py) | 12 | Nine paired rounds on fixed inputs per case, after checking numerical equivalence. |
| [Storage](experiments/storage.py) | 7 | Materialized payload bytes on three shards, with lossless reconstruction checks. |

## How to read a case

In [oss-q084](data/cases.jsonl#L84) an editor must complete a name after two characters. Its baseline suggests the most common matching identifier in the training files. On three held-out groups of Python files, the baseline averaged 43.8% accuracy. The most frequent eligible name earlier in the same file reached 60.4%. The most recent one reached **65.0%** and led in all three groups. [See the observations](data/measurements.jsonl#L84) and [matching rules](data/answers.jsonl#L84).

Each JSONL row joins by `id` or `case_id`. The `base` array and lettered intervention arrays are paired by index. The protocol describes the inputs, ordering, split or repetition. Relative source links open the included experiment code. The key records the original revision separately. The release record retains both original and updated module hashes. Search for the experiment slug in the linked module. The source date records this snapshot, with no claim about a model's knowledge cutoff.

## What validation establishes

* Run the same workload for the baseline and each alternative. Compute each arithmetic mean to nine decimal places. Subtract baseline from measured value for a higher-is-better metric, reversing subtraction for a lower-is-better metric.
* Require at least three paired observations and a unique largest positive effect. Require its mean winner to lead or tie for first, including the baseline, on more than half the individual observations. Of 110 candidates, 106 passed. The four excluded comparisons and their scores are in `screened_out` in the [release record](data/release.json).
* Each case has three authored calibration examples covering the winner, a measured alternative and an untested near miss. Validation checks labels against the key and exercises the scorer. There are **no new proposer or judge model scores** in this edition.
* The same data informed case selection and the reported rankings. These are descriptive, retrospective results. Cases share sources and differ in difficulty. A majority on three splits does not establish statistical significance or expected production gains. Simulated mechanisms may favor specific interventions. A proposal marked `NONE` may still work.

### Performance scope

CPU timings cover a single invocation on an already prepared input, after warm-up. Each implementation repeats inside a calibrated batch. The program divides process CPU time by the number of invocations, rotates execution order over nine rounds and compares mean times. Inputs include cached MiniLM vectors, optical digits and generated arrays. The capture used one numerical thread on Linux x86-64 with an AMD EPYC 9V74. Hardware, library builds and workload shape can change the ranking. These timings exclude service queueing, I/O and initial setup. Storage cases measure payload bytes only, excluding object headers, allocator overhead and peak working memory.

## Verify the saved snapshot

Run from `benchmark/proposals/oss` with Python 3.10+ and the standard library.

```bash
python bench.py validate
python bench.py catalog
```

The validator recalculates the effects from raw observations, checks scope and calibration coverage, and verifies hashes for the saved data files and included experiment modules. It does not load the original retrieval corpus or training ledgers. The catalog command prints Markdown including answers.

## Reproduce the experiments

From this directory, use Python 3.12 and the pinned CPU packages. After installation the runner works locally without an API key.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python build.py
```

The default run validates all 106 recorded comparisons and reruns **86 experiments** from scratch. These include 13 ranking simulations, 24 tabular tasks, 27 vision tasks, 10 code tasks, 10 runtime tests and two storage tests. Case identifiers stay fixed. The runner checks the installed inputs, prompt text, calibration examples, winners and deterministic measurements. CPU timings can vary by machine. On Linux x86-64 with AVX2 and FMA, it defaults to the OpenBLAS Haswell kernel because near-ties in the cosine ranking for `oss-q024` can change order on other kernels. It also disables the NumPy AVX-512 sort path when available to reproduce tied pixel-distance ranks in `oss-q077`. Explicit `OPENBLAS_CORETYPE` and `NPY_DISABLE_CPU_FEATURES` settings take precedence.

The remaining **20 comparisons** used external inputs. Cases `oss-q001` through `oss-q013` used recorded training ledgers and a retrieval corpus. Cases `oss-p001`, `oss-p006`, `oss-p013` and `oss-p016` through `oss-p019` used cached vectors, the source index or trial logs. The [saved observations](data/measurements.jsonl) support scoring and winner verification without those inputs. If you already have an authorized copy of the original assets, supply the directory containing the files named in [the input manifest](data/release.json). The runner checks the hashes before starting.

```bash
python build.py --assets /path/to/authorized/assets
```

To capture a new complete snapshot, first commit the experiment definitions, then add `--out path/to/new-directory` to that command. Existing directories and incomplete inputs are rejected.

### Data and software

The implementation uses [NumPy](https://numpy.org/), [SciPy](https://scipy.org/), [scikit-learn 1.8.0](https://github.com/scikit-learn/scikit-learn/tree/1.8.0/sklearn) and Python's standard library. The [bundled dataset descriptions](https://scikit-learn.org/1.8/datasets/toy_dataset.html) credit the individual data sources. The runner reads installed files in place. The [evaluation code](../archive/original/winidea) is provided under [Apache 2.0](../archive/original/LICENSE). See the [source and dataset notes](../../../THIRD_PARTY.md) for reuse terms.

## Run a new evaluation

The wrapper reuses the WinningIdeaBench proposal, matching and scoring code with its data directory set to this edition. For a blind run, restrict the proposer to the generated prompt and keep the judge in a separate session. Model-backed commands send inputs to your configured provider and may incur costs. Use a fresh output path for each setting.

```bash
python bench.py run --model "$PROPOSER" --case oss-q084 --out runs/ideas.jsonl
python bench.py judge runs/ideas.jsonl --judge "$JUDGE" --out runs/judged.jsonl
python bench.py report runs/judged.jsonl
python bench.py check-judge --judge "$JUDGE"
```

Provider-prefixed IDs and replay files follow the [original CLI conventions](../archive/original/README.md#run-it). The report's bootstrap resamples individual cases. Because many decisions share a corpus or generator, interpret intervals cautiously. Keep the 106-case OSS results separate from archived model evaluations.

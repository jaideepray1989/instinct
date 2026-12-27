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

Each JSONL row joins by `id` or `case_id`. The `base` array and lettered intervention arrays are paired by index. The protocol describes the inputs, ordering, split or repetition. Source links point to the committed experiment code at its original path. New snapshots use the current directory at the revision they record. Search for the experiment slug in the linked module. The source date records this snapshot, with no claim about a model's knowledge cutoff.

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

The validator recalculates the effects from raw observations, checks scope and calibration coverage, and verifies hashes for the data files, experiment modules and repository inputs. The catalog command prints Markdown including answers.

## Reproduce the experiments

Use the full repository checkout. Python 3.12 and the pinned packages reproduce the recorded environment. The run itself uses local data and needs no external service or paid model.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python build.py
```

The default run leaves saved files alone. It compares input hashes, parameters recorded in the code, prompts, calibration fixtures and winners. It checks deterministic readings with absolute tolerance 1e-8 and relative tolerance 1e-7. CPU cases must reproduce the winning implementation and pass the repeated-measurement criterion. Different machines can disagree. To capture a separate snapshot, commit the experiment definitions first, then use `python build.py --out path/to/new-directory`. The destination must be new.

### Data and software

The implementation uses [NumPy](https://numpy.org/), [SciPy](https://scipy.org/), [scikit-learn 1.8.0](https://github.com/scikit-learn/scikit-learn/tree/1.8.0/sklearn) and Python's standard library. The [bundled dataset descriptions](https://scikit-learn.org/1.8/datasets/toy_dataset.html) credit the individual data sources. The runner reads installed files in place. Existing [Instinct assets](../../../modelgrove/assets) provide code search examples, MiniLM vectors and outcome ledgers. See the [retrieval comparison](../../../results/README.md) and [memory guide](../../../MEMORY.md) for provenance. The original archived programs retain their [Apache 2.0 license](../archive/slm/LICENSE).

## Run a new evaluation

The wrapper reuses the archived SLM suite's proposal, matching and scoring code with its data directory set to this edition. For a blind run, restrict the proposer to the generated prompt and keep the judge in a separate session. Model-backed commands send inputs to your configured provider and may incur costs. Use a fresh output path for each setting.

```bash
python bench.py run --model "$PROPOSER" --case oss-q084 --out runs/ideas.jsonl
python bench.py judge runs/ideas.jsonl --judge "$JUDGE" --out runs/judged.jsonl
python bench.py report runs/judged.jsonl
python bench.py check-judge --judge "$JUDGE"
```

Provider-prefixed IDs and replay files follow the [original CLI conventions](../archive/original/README.md#run-it). The report's bootstrap resamples individual cases. Because many decisions share a corpus or generator, interpret intervals cautiously. Keep the 106-case OSS results separate from archived model evaluations.

# Matched architecture search baselines

Run from the repository root with the [AutoResearch environment](README.md). This small public run compares five policies on two tasks and two search seeds.

```bash
OMP_NUM_THREADS=1 python -m benchmark.autoresearch.baselines \
  --task search.dnn.ad-fields --task search.gr.session-turn \
  --seed 42 --repeats 2 --out .grove/search-pilot
```

Use `--suite search`, `--suite transfer` or `--suite plateau` instead of individual tasks to cover an entire suite. Choose a new output directory each time. Transfer and Plateau require an evaluator-owned [test pack](README.md). Reserve a development pack for pilots. Keep competitive packs isolated and lock all participant submissions before running the comparison.

```bash
OMP_NUM_THREADS=1 python -m benchmark.autoresearch.baselines \
  --task plateau.gr.household --plateau --pack "$HOME/instinct-judge-01" \
  --policy random --policy bayes --repeats 3 --out .grove/plateau-pilot
```

## Trial budget and feedback

A fresh run measures the starter and allows seven edits. Adding `--plateau` resumes the same four supplied trials for each policy and allows four edits. Improvements then use the incumbent as reference. All policies lock the best eligible validation trial under the suite tie rule. They exclude previously attempted configurations within each session, including failures.

| Policy | How it chooses the next architecture |
| --- | --- |
| `no-change` | Stops immediately and keeps the starter or supplied incumbent. |
| `random` | Draws uniformly without replacement. Validation affects only the final selection. |
| `greedy` | Samples among unused architectures differing from the current validation leader on the fewest axes. |
| `evolution` | Samples up to two parents from the best three eligible trials, recombines axes, mutates one and picks a nearest unused configuration. |
| `bayes` | Fits a Gaussian process to validation gains over one-hot architecture choices. Maximizes expected improvement over unused options with a fixed unit-length RBF kernel. Failed or ineligible trials get a target below the worst eligible gain. |

Evolution and Bayesian search use the random policy's opening draws until three observations are available. A resumed session already has four. By default the three search seeds start at 42. Each policy gets a fresh private random generator keyed by task and seed. Training seeds, test examples and paired refit seeds stay fixed across policies and repeats.

## Reading a comparison

- `plan.json` records the requested policies, tasks, seeds and starting mode.
- `search.jsonl` contains every locked validation history. The runner closes this file and prints the batch receipt before the first test refit.
- `refits.jsonl` contains each judge result with its session commitment, pack identifier, measured scores and assessment. Keep this file with the evaluator until the round closes.
- `summary.json` reports confirmed rates, the mean share of the [reference gain](SCORING.md#share-of-the-reference-gain), the number of sessions that matched the reference, and pairwise differences (left minus right). Tasks whose reference has no practical gain on the test set are left out of the share. A failed gate counts against the rate and has no eligible delta. Mean eligible deltas stay separate by task because metric units differ.

The 95% percentile interval uses 10,000 paired bootstrap draws of tasks after averaging repeats within each task. The interval is omitted for a single task. Repeats measure policy randomness on shared data. Treat intervals on small or correlated task sets as descriptive. Record the code revision and environment alongside the output for reproduction.

## Compression pilot

The [frozen plan](results/compression-pilot/plan.json) pairs five policies across six Plateau tasks with two search seeds each. All 60 [validation sessions](results/compression-pilot/search.jsonl) were locked before the [test refits](results/compression-pilot/refits.jsonl) on one private pack. Each count below is out of 12 sessions. Supported improvements also passed the paired confidence check.

| Policy | Confirmed | Supported | Failed quality gate |
| --- | ---: | ---: | ---: |
| No change | 0 | 0 | 2 |
| Random | 2 | 1 | 3 |
| Greedy | 7 | 5 | 2 |
| Evolution | 6 | 5 | 2 |
| Bayes | 6 | 6 | 2 |

Keeping the incumbent serves as a negative control. It earned zero improvements. On `plateau.vision.dye-unmixing`, even that incumbent failed the starter quality gate in both repeats. Its mean test RMSE was 0.06285 against the starter's 0.04783, beyond the 5% tolerance. All ten sessions on this task failed the starter gate. The [paired comparisons](results/compression-pilot/summary.json) cover only six tasks with shared refits, so these counts give limited evidence for ranking policies.

To repeat the design, use a fresh pack and a new output directory. The new test draws and training seeds can change the scores. To verify the published locks and recalculate the summary from the recorded measurements offline, run `python -m unittest discover -s tests -p test_autoresearch_pilot.py`.

```bash
export OMP_NUM_THREADS=1
pack="$HOME/instinct-compression-pilot"
python -m benchmark.autoresearch provision "$pack" --suite plateau
python -m benchmark.autoresearch.baselines --plateau --pack "$pack" \
  --task plateau.gr.household --task plateau.temporal.motor-inertia \
  --task plateau.slm.dialogue --task plateau.tabular.dual-gauge \
  --task plateau.dnn.lesson-fit --task plateau.vision.dye-unmixing \
  --seed 42 --repeats 2 --out .grove/compression-pilot
```

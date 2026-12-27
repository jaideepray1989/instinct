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
- `summary.json` reports confirmed rates and pairwise differences (left minus right). A failed gate counts against the rate and has no eligible delta. Mean eligible deltas stay separate by task because metric units differ.

The 95% percentile interval uses 10,000 paired bootstrap draws of tasks after averaging repeats within each task. The interval is omitted for a single task. Repeats measure policy randomness on shared data. Treat intervals on small or correlated task sets as descriptive. Record the code revision and environment alongside the output for reproduction.

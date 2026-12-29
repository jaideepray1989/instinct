# Paired memory evaluation

Use Python 3.12 on Linux with the Instinct CPU environment. The adapters use the registered model menus and the benchmark's public-trial and scoring code. The operator controls data access. Set PYTHONPATH to the Instinct checkout root. Replay can run in the checked-out example directory. A fresh private evaluation requires a clean working copy of this example outside the checkout. A complete example is included in the evidence package.

## Roles

| File | Responsibility |
|---|---|
| `base.py` | Provision public histories separately from private evaluation panels. |
| `reader.py` | Give a reader exactly two plans, validate requested IDs, expose scoped evidence and verify retained sources with `ResearchMemory`. |
| `adapters.py` | Check proposals against the menu, construct the anonymous review, preserve the lead or commit an interaction label. |
| `execute.py` | Run the two pairs or the registered factorial, verify locks, share exact fits, then call the benchmark judge. |
| `replay.py` | Verify decisions, public commitments, measured scores, prediction labels and confirmation end points. |
| `statistics49.py` and `analyze.py` | Compute the paired analyses in PLAN.md. |

## Reproduce or extend

The code uses the Instinct revision recorded in the release. Install its CPU dependencies once. Use normal Python with assertions enabled. A run directory is single use. Copy only code, KBs, protocols and prompts to start a different run. Preserve both prompts and responses in each run.

```bash
export PYTHONPATH=/path/to/instinct
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install -r "$PYTHONPATH/benchmark/autoresearch/requirements.txt"
```

For the complete recorded run, cd to the study directory. These checks do not require a model key, a private pack or training.

```bash
sha256sum --check --quiet preregistered.sha256
python -m unittest discover -v
python recordings.py restore
python analyze.py
python novelty.py
```

To recompute only the statistical tables, use `python replay_tables.py`. This consumes the 147 rows of `tables/paired.csv`. Task identity and suite stay paired across policies and draws. The restore command reruns the decision pipeline with the recorded validation fits and checks every session digest before associating the measured refits. Every binary outcome can also be checked from the included refit measurements. A fresh run does not recreate the private seeds.

### Fresh evaluation protocol

1. Make empty directories `packets` and `decisions`. Run `python base.py setup` and `python base.py private`. Keep the private directory outside all participant workspaces. Record the digest of PLAN.md, panels.json and stage prompts before scoring. The private panel must stay paired across arms.
2. Start three independent researcher contexts. Give each instructions.txt, drafts.txt, public/tasks.json and optional matching public/code files. Save `decisions/draft{d}.json` for d = 1, 2, 3. Run `bash prepare.sh`. The packet includes both initial plans but excludes the unused reserves. The A policy uses the first two Plateau options or first Interactions prediction directly. Optional `python execute.py warm` validates only A's committed opening pairs.
3. For each of B, C, D and each draw start a fresh proposer with instructions.txt, prompts.txt and its matching packet. Have the operator run the commands in prompts.txt after each response. Replace absolute environment paths in those historical prompts with the chosen interpreter, working directory and checkout. Each job has two alternative slots. Preserve the order of recall, reflection, adaptation, relevance checks and ranking. The memory object implements only recall and reflect. No model weights or network clients are built in.
4. Run `python adapters.py B1` and repeat for the remaining eight jobs. Each invocation returns a file ID. Give a separate reviewer instructions.txt, review.txt and only the corresponding packets/review{ID}.json. Save decisions/vote{ID}.json. Check each response with `python check_choices.py {ID}`. Do not give the reviewer the origin mappings, history citations, previous aggregate performance, task roster or other votes.
5. Run `python execute.py start` to freeze the predictions and conduct the opening rescues and all factorial validations. Give three fresh continuation contexts instructions.txt, finishing.txt and their respective packets/last{d}.json only. Collect decisions/last{d}.json and validate with `python check_choices.py {d}`. Identical within-draw histories receive identical decisions.
6. Run `python execute.py last`, then `python execute.py audit`, then `python execute.py score`. Only after all locks are verified should the scoring worker receive the private packs. Call `python analyze.py` for analysis. If changing any inputs start with a new run directory. Do not mix caches across revisions or packs.

Only the requested selections and explanations were recorded. The current run used isolated model contexts sharing a filesystem under explicit read restrictions. For a challenge with untrusted participants, export the per-stage views to separate machines or sandboxes. Prompt instructions alone cannot enforce access control. No evaluated outcomes are written back to memory.

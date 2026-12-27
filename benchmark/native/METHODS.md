# Native code search, controls and reproduction

## What changed

The [earlier experiment](../README.md) used OpenEvolve to search a fixed five-bit space. Here native GPT-6.3 Codex agents wrote new Python programs, observed validation results and revised their implementations. No external provider or LLM API was used. We used a custom local train, score and retain loop. The small-model experiment is a separate study. Changes in search space and training budgets prevent a causal comparison of the GPT and Qwen results.

The [plan](PLAN.md), [common brief](TASK.md), [agent prompt](PROMPT.txt), [scorer](engine.py) and [auxiliary evidence](results/outcome_graph.json) were frozen at [81ad209](https://github.com/jaideepray1989/instinct/commit/81ad209ca7a8059016ea5a5fbed5d9158c8be0b8). The research folders were created by [provision.py](provision.py). Each session began with a clean conversation fork. Each used a separate directory on a shared machine. The instruction restricted agents to that directory and the training entry point. They had no test results or target benchmark history in their folders. The folders share a filesystem, so isolation relies on the session instructions. All submitted programs were archived. Session timings and internal token counts were unavailable, so there is no dollar-cost estimate.

## Four conditions

Every agent received the same task and starter code, including the training and model interfaces. Only the reference files varied. Each of five session groups had one agent per condition. The numeric suffix gives the group and matched training seed. The GPT sampling randomness was not externally seedable. Agents could reuse insights across the nine tasks in their own run. There were five independent coding contexts per condition, not 45.

| ID | Access | Question |
|---|---|---|
| J | Starter and task instructions | What can GPT discover on its own? |
| Q | Starter plus 60 files from pinned source manifests of eight repositories | Can an agent extract guidance from code directly? |
| H | Starter plus ModelGrove L1 questions, L2 answers, actions, checks and evidence text | Does the curated implementation knowledge help? |
| U | Same as H plus measured outcome cards | Does access to past experiments change results? |

Agents read local references at their discretion. The graph is rendered as searchable per-repository Markdown, without a compulsory top-k retrieval prompt. Raw access covers the manifest files used to build the KB. It excludes uncited files, repository history and online search. The H and U exports include 119 playbooks from eight repositories. The raw source snapshot was verified with ModelGrove's whole-file and line-span hashes. Consult individual notes for agent-reported use. A reference in notes cannot establish a causal link to a particular code change.

### Building outcome cards

The U condition includes a separate [outcome graph](results/outcome_graph.json) with 3 L1 questions, 24 L2 playbooks and 48 measured evidence cards. Each measurement links to six rows in [pilot.csv](results/pilot.csv), three paired seeds for both the candidate and its reference. The agent sees the action, change in validation NDCG and per-seed differences for each auxiliary dataset. The graph uses ModelGrove's schema and links. No test outcomes enter these cards.

* [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) uses user IDs 1 through 1600. There were 1,599 eligible histories.
* [Amazon Patio, Lawn and Garden](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html) uses the 2014 5-core review file. There were 1,409 eligible histories.

GroupLens at the University of Minnesota collected MovieLens 1M and 100K. See F. Maxwell Harper and Joseph A. Konstan (2015), [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872). The [1M](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt) and [100K](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt) usage licenses require permission for dataset redistribution or commercial use. For the Amazon data, see J. McAuley, C. Targett, J. Shi and A. van den Hengel (SIGIR 2015), [Image-Based Recommendations on Styles and Substitutes](https://cseweb.ucsd.edu/~jmcauley/pdfs/sigir15.pdf).

The [pilot](pilot.py) crosses two auxiliary datasets, three model families, three seeds and [nine configurations](results/interventions.json). It probes learning rate, context length and scoring with popularity, title cosine, co-occurrence and combinations. Transfer between movie datasets and Amazon categories was intentional. Catalog or reviewer overlap is possible. No record linkage was performed. These are separate releases or categories, not a guaranteed entity-disjoint sample. The measured condition receives both more ideas and 162 precomputed training results. Its comparison with H estimates that bundle. It cannot distinguish the value of the card format from the value of extra experiments. No raw arm was given the pilot CSV.

## Search loop

Each session tackled MovieLens 100K, Amazon Musical Instruments and Amazon Digital Music. The [data procedure](../METHODS.md) and [split hashes](../results/datasets.json) are unchanged. Only data and starter code transfer from the previous target experiment. We used 6,542 eligible histories. The next distinct interaction timestamp is the target group. Score all items except the complete previously observed prefix. Ratings are implicit events regardless of sentiment. User-level cutoffs allow later events from other users in training. These target benchmarks have been evaluated before, so this is a fresh agent comparison on known datasets.

Each program defines a build function taking the domain, model family, trial and training tensors. It returns a trainable PyTorch module, AdamW learning rate and a hypothesis. The module scores the full catalog. Trial 1 is fixed. Each wave has five trials per task and one validation report. Later files can import earlier files. This gives three opportunities for feedback after the initial proposals. Choices are accepted or discarded by the highest final-epoch validation NDCG, with ties resolved in favor of the earlier program. Agents could change the architecture, optimization settings and scoring code. Full softmax cross entropy, data sampling, padding convention, five epochs, 4,096 training pairs per epoch at most, and batch size 256 are fixed.

Programs may use training-only counts and title features. Many submissions combine inference-time statistics with the learned ranker. Item co-occurrence estimated by matching prefixes can conflate users. Hybrid results measure the entire ranking pipeline. The score does not estimate how much a standalone neural layer improved. Resource limits cover trainable parameters and CPU time. A large fixed item-to-item matrix can still be expensive at serving scale.

Each trial is capped at one million trainable parameters and four CPU seconds on one thread. A signal can return late. The [recorded cap decision](LIMITS.md) preserves such scores for inspection and excludes them from selection. Failed slots keep the previous incumbent. Cold starts and changing machine load affect timing. Different prompts and agent generation costs are not equalized. The CPU comparison stops each arm's prefix at the minimum total CPU time used by any arm for that task and matched group. It does not reorder completed trials or include language-model overhead.

## Scoring

The [selection file](results/selection.json) records hashes for all wave programs, validation scores and the evaluator. Validation picks are recorded at slots 5, 10, 15 and 20. Only the trial-20 choice per task and session gets five fresh test refits. The unedited model also gets five fresh refits per task. The test split is opened by the refit process after selection. Test histories include the validation group. No test outcome selects a candidate. No retraining on validation data occurs.

NDCG@10 uses binary relevance, log-base-two discounts and ideal gain for all positives up to ten. Recall@10 divides top-ten hits by all positives. Hit rate@10 measures whether at least one target was found. Average over users, fresh seeds, nine equally weighted tasks and five sessions. Search quality is the mean running best validation NDCG across all 20 slots (AUBC). The 90% threshold is the common starter plus 90% of the gap to the highest score observed in the four conditions on the paired run and task. A miss costs 21 trials. This reference depends on the programs tried. It is not a global optimum.

The binary files in results named for each domain use little-endian unsigned 16-bit values in row-major order. Row zero is target count per user. Later rows are ten-bit hit masks, least significant bit first, in the order of the matching domain in refits.jsonl.gz. These files contain no user identifiers. The independent [analysis](analyze.py) recomputes each ranking metric from the masks.

We resample the five run groups as blocks. The same path draw applies to every model family, dataset and condition. For held-out NDCG also resample the five refit seeds and the users within each dataset, sharing those draws across arms and families. Intervals are paired percentiles across 4,000 draws conditional on these datasets. The five-run sign-flip diagnostic uses all 32 paired swaps, assuming exchangeability under the null. The smallest two-sided value is 0.0625. Intervals have limited precision with five runs. Do not use them as evidence of generalization to new tasks. Other contrasts and subgroups are exploratory and unadjusted.

## Reproduction

Run commands from `benchmark/native/`. Use Python 3.12 on Linux. To verify the committed results offline, only NumPy and the ModelGrove checkout are required.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
python analyze.py
python audit.py
python -m unittest -v test_native.py
```

To retrain from the saved Python programs, use a separate checkout. The commands regenerate files. Install the pinned [parent environment](../requirements.txt). The parent download also obtains Qwen weights for its earlier experiment. No Qwen inference occurs here. Review the upstream data licenses before download.

```bash
python -m pip install -r ../requirements.txt
bash prepare.sh
python replay.py
python refit.py
python diagnose.py
python analyze.py
python audit.py
```

The default replay checks all trial-20 validation winners. Add `--all` to replay every valid proposal. The timer is off for replay because the original failures and late scores are already preserved. Floating-point results may vary by runtime. To create new agent folders, use `python sources.py` followed by `python provision.py .work/sources`. Assign a fresh coding context to each folder, using PROMPT.txt with its ID substituted. Then run `python freeze.py` before refitting. The original agent transcripts and sampling states cannot be regenerated. The authored Python programs and their measured outcomes are reproducible artifacts.

## Reuse and diagnostics

Recreate the validation-only example bank with `python lessons.py`. Try the query below. The output links the selected interventions and program files for two related playbooks.

```bash
python lessons.py --ask "Which GR programs worked on ml100k?"
```

The [case table](results/cases.csv) and [compressed graph](results/cases.json.gz) were generated after the selections. There are nine task questions, four condition playbooks for each and one evidence card per agent selection. Each card links to a digest-checked validation row and the submitted wave file. Imported earlier waves in the same directory are also needed. The suggestions reflect bundles of changes. A winning configuration does not identify the effect of its individual components. These examples are deliberately separate from the eight source graphs. Do not feed them into evaluations on the same tasks.

The [initialization diagnostic](results/initialization.csv) compares the selected model before and after five epochs on validation. It uses one fresh seed, keeps training-only features and inference priors in place, and does not affect test selection. A large score at initialization can indicate useful nonparametric features. Some architectures have trainable components with very small weight in their final ranking, so gains in the full pipeline need not come from a better neural backbone.

Use `python plot.py` to rebuild the [figure](results/comparison.svg). The left panel shows the best score observed after each trial. Agents saw feedback at the end of each group of five, not after individual points inside a group. The right panel includes every paired session-level difference, together with the pooled estimate.

## CPU checks

The [comparison rule](CPU_CHECK.md) for the secondary held-out analysis was locked in [d6b8abf](https://github.com/jaideepray1989/instinct/commit/d6b8abfd663fd007be6e79a5778fdb5200f2ebaf) after the same-CPU validation check and before inspecting test scores. The original [selection](results/selection.json) was frozen in [1eaf23e](https://github.com/jaideepray1989/instinct/commit/1eaf23ed84fcebe76acaf9868a400d98faf1face). The [time-matched selection](results/cpu_selection.json) changes 98 choices. There are 490 extra fresh test fits. The other 82 choices reuse their existing refits. Read the additional binary hit vectors in cpu_refits.jsonl.gz row order with the corresponding domain's user count. A CPU cutoff can fall in the middle of a wave. We use submission order within the wave, with no credit for a partially completed fit. This is a replay with fixed proposals, not an online experiment under an explicit time limit.

The CPU diagnostic counts process time for the training and scoring calls. The one-off pilot estimate reproduces all 162 pilot scores and measures the CPU used for those fits on a separate pass. It excludes title encoding, agent inference, file downloads, human curation, serving, verification runs and fresh test refits. It is a narrow estimate of search cost. It is not a claim about total developer time, dollars, latency or GPU hours.

Use the first two commands below to recompute both cost comparisons offline. The last three rerun the training components and are optional. Regenerate the reports after a fresh run.

```bash
python cost.py
python cpu_report.py
python pilot_cost.py
python cpu_select.py
python cpu_refit.py
```

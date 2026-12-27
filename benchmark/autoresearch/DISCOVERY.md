# Discovery calibration

[All 50 tasks](discovery/README.md) · [Run the benchmark](RESEARCH.md#discovery) · [Scoring](SCORING.md#hard-discovery) · [Per-family data](results/discovery-hard/summary.json)

**Research question.** Can a new architecture beat an already competitive model on more than one workload? New Discovery runs start with a validated incumbent, preserve six of the eight experimental slots for the researcher, and score performance on two fresh workloads. The task IDs, data generators, train/validation splits, optimizer, model budget and public interfaces are unchanged. Use `--classic` to reproduce the original starter.

## What changed in calibration?

| Frozen workflow | Classic | Stronger incumbent only | Hard | Mean hard points |
|---|---:|---:|---:|---:|
| Independent | 48/50 | 16/50 | 14/50 | +1.60 |
| Memory expansion and review | 47/50 | 17/50 | 15/50 | −2.15 |

The stronger opponent accounts for most of the drop. Applying the classic rules to the new incumbent reduced the pass count by 32 for independent generation and 30 for memory expansion. Increasing the margins and adding the regression veto then removed two more passes in each workflow. This breakdown holds the selected designs, data and refit seeds fixed. The estimated effect of each change depends on the order in which it is applied.

Only three pass/fail outcomes differ between workflows under the hard rules. Two favor expansion and one favors independent generation. The observed difference is too small to rank the two strategies reliably. The expanded workflow had an additional severe regression on [image denoising](discovery/quality/vision/salt.md), which reduced its mean points.

Difficulty varies across families. Neither frozen workflow passed any of the seven retrieval or seven ranking tasks. On the seven time-series tasks, each passed five. Read the continuous scores alongside the thresholds and inspect [the family breakdown](results/discovery-hard/summary.json) before drawing conclusions. A zero pass count for these submissions does not establish an unsolvable task.

## Constructing an incumbent

Three independent designer contexts received public problem statements, model interfaces and constraints for disjoint sets of tasks. They had instructions to work without reference solutions, prior submissions, network access or training. They supplied [50 alternatives](discovery/candidates.jsonl), one per task. Each candidate has a trainable prediction head. Some incorporate domain features such as signal correlations or pairwise item relationships. The opponent is the task's original reviewed [reference architecture](discovery.py).

The [selection procedure](incumbents.py) uses only training and validation data. Fit each design from scratch on the same two standard validation seeds. Require an improvement over the original starter. Rank eligible designs by their validation mean on three additional seeds from [the configuration](configs/discovery.json), breaking ties by element count and then name. All 50 incumbents improve upon their original starter on standard validation. The selection procedure chose 44 new alternatives and six original references. The [frozen archive](results/discovery-incumbents.jsonl) stores the source IDs and per-seed measurements. The two recorded validation trials supply the start of each hard session. Private packs never influence incumbent selection.

The two stages of validation use the same examples with different training seeds. This reduces sensitivity to initialization and does not remove selection bias on the validation split. The published incumbents are fixed development baselines. They are not estimates of the best achievable model.

## Matched difficulty check

The pilot reuses the two proposal batches from an earlier GPT-6.3 Astra High study. Three researchers divided the 50 tasks. Each first generated five independent hypotheses and implemented its top two. After those files were frozen, each researcher could read paper notes and analogies from synthetic Search and Transfer validation results, add two ideas, review all seven and submit two models again. Both shortlists were fixed before training. Reused candidates have identical source. The model setting comes from the operator launch configuration.

The [saved proposals](discovery/proposals.jsonl) retain the ideas, critiques, code, choices and IDs of the previously selected designs. For each task and workflow, the evaluator reran the two proposed architectures and retained the original selection, even when the stronger incumbent would have won validation. It checked that the selection still won among the two submissions. Both arms used the same training conditions. All 100 [selections](results/discovery-hard/sessions.jsonl) were locked before test scoring.

On each of two new packs, the evaluator refit the original starter, incumbent and frozen designs on three paired seeds. Classic scoring uses the original starter, 1% error or 0.002 NDCG margins and the paired majority rule on both packs. Hard scoring uses the new incumbent, larger margins and the severe regression veto. Differences reflect the combined change in baseline and rules. See the [refits](results/discovery-hard/refits.jsonl) and [receipts](results/discovery-hard/receipts.json).

These researchers saw the original starter and had two proposal slots. They never saw the new incumbents. The results measure difficulty for fixed submissions, not how well a fresh agent would perform using all six remaining edits. The same choices were tested twice, so the sample contains 50 paired tasks. Test packs use separate draws and training seeds. Public data sources may reuse the same underlying examples. A new experiment should use fresh, access-controlled test packs and withhold the archive, case pages and researcher submissions.

## Reproduction

Use the [CPU environment](README.md#run-an-experiment). To verify the archive, recompute all scores and check the case pages without executing the submitted architectures, run the following from the repository root.

```bash
python -m benchmark.autoresearch.report --check
python -m unittest discover -s tests -p 'test_autoresearch_challenge.py' -v
```

To rebuild selection measurements or test the frozen proposals on fresh packs, first review all source in the candidate and proposal files. The operator executes trusted Python in process. Use an isolated environment for untrusted code. New run receipts include local timing and will differ.

```bash
root="$HOME/instinct-calibration"
mkdir "$root"
python -m benchmark.autoresearch.incumbents "$root/incumbents.jsonl"
python -m benchmark.autoresearch provision "$root/pack1" --suite discovery
python -m benchmark.autoresearch provision "$root/pack2" --suite discovery
python -m benchmark.autoresearch.discovery_replay "$root" "$root/results" --reviewed
```

The replay always uses the checked-in incumbent panel for comparability. Rebuilding the selection measurements above writes a separate audit file. Keep the raw packs and their seeds private. The replay prints a lock digest before test scoring.

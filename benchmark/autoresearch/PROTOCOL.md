# Instinct AutoResearch evaluation protocol

[Overview](README.md) · [Architecture Search](search/README.md) · [Transfer](transfer/README.md) · [Plateau](plateau/README.md) · [Diagnosis, Discovery and Interactions](RESEARCH.md) · [Scoring](SCORING.md) · [Matched baselines](BASELINES.md)

## Unit of evaluation

A task fixes an input contract, a trainable model family, a budget and a target metric. Each session tests one research policy on that task. Record who proposed each architecture, the version of the agent, its reasoning and tool budgets, and all failed trials. Run multiple independent sessions before comparing agents. Keep related tasks together when estimating uncertainty across data sources.

Task IDs follow `suite.family.slug`. The [suite configuration](configs/suites.json) defines evaluation access, starting modes and tie rules. The [shared protocol](configs/protocol.json) sets resource limits and seeds.

### Diagnosis, Discovery and Interactions

The [research protocol](RESEARCH.md) specifies the three additional designs. Diagnosis requires a pre-edit causal prediction and a registered adapter. Discovery requires reviewed model code. [Hard Discovery](DISCOVERY.md) uses two fixed starting trials, up to six new edits and two fresh test packs by default. Interactions requires a prediction before a full two-factor experiment. All four models share 24 paired refits on each of two private workloads. Only matching interval-supported categories receive a forecast score. All three use private packs, paired seeds and the secondary metric tie rule.

### Architecture Search and Transfer model families and data

| Family | Architectural requirements | Evidence |
|---|---|---|
| [GR](recsys.py) | Learn a normalized distribution over eight groups and eight conditional slots. Rank all 64 items using the joint score. | Simulated event streams isolate calendar signals, mixed intent, time gaps and catalog changes. |
| [DNN](recsys.py) | Retain learned neural scoring over the provided fields or each candidate in the slate. | Ten simulations cover search, clicks and choice. The [code search task](search/perf/dnn/support-search.md) generates 14 candidates with five noisy similarity scores per query and changes calibration across splits. |
| [SLM](language.py) | A small neural decoder consumes the complete observed prefix and predicts one target. Compare recurrent, convolutional, attention and other learned mixers. | Six tasks use 12 scikit-learn Python source files grouped by package and split. Files are disjoint, although short prefixes can recur. Fourteen controlled tasks test memory, routing and order. |
| [Vision](vision.py) | Preserve the supplied scan or scene and the output resolution or label vocabulary. | Nine tasks partition the [UCI optical digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) into 999/399/399 rows before processing. Six use procedural scenes. |
| [Tabular, temporal and sets](structured.py) | Respect the feature and time horizon contracts. A set model must be invariant to element order. | Wine and Breast Cancer come from [scikit-learn datasets](https://scikit-learn.org/stable/datasets/toy_dataset.html). Preprocessing fits on training data. The other thirteen tasks use controlled simulations. |

### Architecture Search, version two

The [current version](search.py) changes the first one in four ways.

| Change | Reason |
|---|---|
| Every model trains for 384 steps instead of 96. | Some designs lost only because training stopped early. With the first version's menus, the longer schedule turns 39 losing settings into practical improvements and does the reverse for 6. |
| Eight tasks offer more settings. | On six of the first version's tasks, no setting beat the starter by a practical margin on both validation and test. |
| [Nested brackets](search/quality/slm/nesting.md), [service alerts](search/quality/slm/alerts.md) and [price thresholds](search/quality/tabular/tariff.md) replace `marked`, `motif` and `progression`. | The `marked` and `motif` starters already had a test loss below 0.01, so there was little left to improve. `progression` had 89 test rows, too few to tell its designs apart. |
| Scores include the share of a [reference design's](#reference-designs) gain. | Seven random tries already improved most starters. |

The other 17 tasks keep their data, seeds and starters. The [code search task](search/perf/dnn/support-search.md) also offers `ranks` in place of `relative`, which would equal `raw` in its new linear scorer. The [first version's sessions](results/retired-search.jsonl) and [refits](results/retired-refits.jsonl) can still be verified, but they can't be continued or refitted. Don't compare scores between versions. Transfer and Plateau still train for 96 steps. Two Interactions tasks reuse data that `search.slm.marked` and `search.tabular.progression` introduced.

### Plateau model families and data

The 30 Plateau tasks offer 108 or 144 configurations each. Architecture decisions include how to combine signals, which context to retain, how to share parameters and where to spend a limited model size budget.

| Tasks | Input and transfer conditions |
|---|---|
| [5 SLM and 5 GR](plateau_sequence.py) | Two decoders use 12 scikit-learn source files partitioned by module before extracting prefixes. The other three use generated sequences. Five retrieval experiments change the distribution of catalog events and require group and conditional slot predictions. |
| [5 vision and 5 DNN](plateau_perception.py) | Two image tasks apply new perturbations to the same 999/399/399 digit partition used in Architecture Search and Transfer. Three generate scenes. The five rankers learn from simulated choices and clicks under changes in user behavior or context. |
| [3 tabular, 4 temporal and 3 sets](plateau_structured.py) | The assay task withholds the target feature from the Wine data. The bag regression task reuses the digit partition. Eight simulations change sensor, process or population conditions. The three set tasks require order-invariant predictions. |

Six Plateau tasks use real inputs. The Wine task and all three digit tasks reuse the underlying held-out rows from the Architecture Search suite. A new pack can change a transformation, subsample or initialization while retaining those source rows. Keep tasks that share data together when estimating uncertainty.

The data include shared sources and different levels of difficulty. Synthetic tasks measure specific inductive biases. The supplied rules can favor a particular architecture. Results on these tasks alone cannot establish production gains.

## Participant and operator roles

1. The operator fixes a checkout, CPU environment and task list. Architecture Search uses reproducible test splits. For all other suites, provision a fresh private pack before each round and record its digest independently. By default `provision` covers all five private suites. Use e.g. `--suite diagnosis` to select one.
2. Give the agent only the output of `export`. It includes development arrays, a model file, the task specification and submission rules. Keep the generation code, test arrays, results and session files on the operator side. The agent may inspect training data and use validation feedback. Never update weights on validation examples.
3. Record a hypothesis before every trial. For example, predict which failure mode a gate should address and what would falsify that prediction. Submit a complete set of choices or a reviewed model file. An agent may adapt after each validation result.
4. Charge every submitted trial, including duplicates and failed fits. A malformed CLI invocation before submission does not start a trial. Trial 1 is the fixed starter. At most seven other submissions are allowed. The operator controls the session log, environment and external task budget.
5. Commit one eligible model per task before viewing any final scores. Record the lock receipt outside the session file. The default maximizes validation gain. Architecture Search and Transfer break ties in favor of the earlier trial. Plateau favors a smaller model for equal quality gains and better quality for equal size savings. A stable digest of the candidate breaks remaining ties. A participant may explicitly pick another eligible model or retain the starter.
6. The evaluator refits the selected model and baseline on the same three new seeds and the original training data. Reuse the identical fit if the starter is selected. Run the final evaluation once per committed submission after all participants have locked. Record unsuccessful or incomplete sessions in coverage statistics.

## Plateau starts

Choose one mode before collecting proposals. A fresh search starts at trial 1. For a continuation, use [`export --plateau` and `start --plateau`](README.md#resume-a-stalled-search). All researchers on the same task receive an identical four-trial history. Trial 2 improved on the starter in every released history. Trials 3 and 4 failed to displace it. A quality gate failure can count as a miss. The researcher has four submissions left. The evaluator checks the exact supplied history before any final fit.

**How we chose the histories.** The [screen](plateau.py) uses validation only. For each task it measures the starter, the seven random control choices and 24 other configurations sampled without replacement using a separate fixed seed. It tries the fifth-best eligible improvement as the incumbent first, then searches for a feasible alternative if necessary. It requires two subsequent misses and at least one untried eligible choice with a strictly better validation result. Between one and four such choices remain in the 32 measured configurations per task. The rest of the grid is unscreened.

**What counts as a breakthrough.** The evaluator refits the incumbent, starter and selected model on the same three seeds. Identical models can share fits. The ordinary `gain` uses the starter. The `plateau` fields compare with the incumbent. For a quality task, use the signed change in the mean metric. For a size task, divide the further reduction in model elements by the original starter size. Size proposals must preserve quality against **both** the starter and the incumbent on validation and test. A failed gate yields a null `test_delta`. The [scoring rules](SCORING.md) require practical gains on both splits and report uncertainty separately. The archived development screen used starter-only gates and any strictly positive gain. Its remaining choices may fail the current criteria.

**How to audit.** Run `python -m benchmark.autoresearch.screening` to replay all 30 histories from the [control](results/search.jsonl), [additional measurements](results/plateau-probes.jsonl) and [locked starts](results/plateaus.jsonl). Add `--refit plateau.slm.operator` to retrain that panel on both validation seeds. Keep the screen and result pages away from participants. The histories deliberately select problems with remaining validation improvements. They cannot estimate how often a naturally stalled search can recover, and a validation improvement can still regress on transfer.

## Trust boundary

The JSON architecture path calls only bundled model builders. A custom submission defines `build(task)` and returns a PyTorch module with the original output shape. The operator must check that it uses legitimate trainable layers, observes the family contract and uses no external state, fitted lookup data, generator shortcuts, hidden label access or unregistered model weights. Reviewed code receives the full task object. Check that it ignores evaluator-only metadata such as `task.shift` and `task.source`.

**Python submissions execute in the evaluator process.** The local harness assumes trusted, reviewed code. Resource limits and lock digests guard against mistakes, but cannot isolate arbitrary Python or authenticate a file controlled by a participant. Run untrusted agents on separate machines and allow only the JSON track until a model has passed independent review. Keep evaluation files outside the participant environment. For formal comparisons report the choice-only and open-code tracks separately.

## Fixed resources

- CPU reference environment uses Linux x86-64, Python 3.12 and the [pinned CPU dependencies](requirements.txt). One PyTorch thread, deterministic algorithms and no accelerators.
- Use AdamW with a fixed task learning rate, weight decay 0.01, gradient norm clipping at 1 and 64 examples per update, sampled with replacement. Each task uses the same number of updates for all models. Check the task page for the exact count. Classification and ranking minimize cross entropy. Regression minimizes mean squared error.
- One fit has a six-second process CPU limit, including construction, training and inference. Data preparation and PyTorch's one-time optimizer import run before this timer. Each architecture has at most 200,000 scalar parameter and registered buffer elements. The model must have trainable parameters. Do not change model size between training and inference.
- The two validation seeds are 209 and 331. A dedicated sampler generator keeps batches aligned across architectures. For Architecture Search, refit seeds are 1103, 1301 and 1453. The five private suites draw independent refit seeds and keep them in the private pack.
- A private pack contains an NPZ test workload per task and a manifest of sample seeds, model seeds, protocol identifiers and file checksums. The Transfer and Plateau pilots used separate packs. Their hashes are recorded in the results. New draws should differ. The generator families and public source datasets remain discoverable. Private draws alone cannot prevent prior familiarity with the task.

## Metrics

For each model compute the mean of the per-seed scores. Higher accuracy and NDCG@10 are better. Lower log loss in nats and RMSE are better. NDCG uses a single relevant target, a discount of `1 / log2(rank + 1)` through rank ten, and zero beyond. Stable candidate order breaks ties.

**Quality** uses the signed difference from the starter, reversing subtraction for losses. A negative value is a regression. Report each metric separately.

**Performance** uses the fraction of model elements saved, `1 − selected_size / starter_size`. A reduction counts only when mean accuracy or NDCG drops by at most 0.02 absolute, or mean RMSE or log loss increases by at most 5% relative. Apply the gate again at test time. Report a failed gate as a failure with missing size credit. These tasks measure compactness. CPU times are diagnostics and include machine-dependent overhead.

The study records first-edit gain, the best eligible gain through each trial, mean of that curve through trial eight, failed attempts, and held-out paired gains. Early stops carry the best result through unused slots. The three test pairs share examples. The number of positive paired quality differences measures seed consistency, including on size tasks. It is insufficient for a significance claim. Avoid averaging raw losses, ranking metrics and size fractions into one score.

## Reference designs

For each of the 100 tasks in Architecture Search, Transfer and Plateau we trained every setting on the two validation seeds. The reference is the setting that the suite's own rule would select from that complete list. Test results played no part, so an agent can find the same design. The [reference records](results/references.jsonl) hold the chosen setting, its validation result and the number of settings trained.

The evaluator retrains the reference when it scores a session and reports the [share of its gain](SCORING.md#share-of-the-reference-gain). The score file leaves out the reference's settings. The records and case pages disclose them, so keep both away from participants.

To repeat the screen for one suite, run this command. Plateau has the most settings and takes the longest.

```bash
python -m benchmark.autoresearch.reference --suite search --workers 2 --out .grove/references.jsonl
```

## Published control

The [search records](results/search.jsonl) cover 800 proposals and 1,600 validation fits across the 100 grid tasks. They include model sizes, losses, CPU times, lock summaries and receipts. The [final records](results/refits.jsonl) contain 300 pairs of test scores. The Architecture Search and Transfer controls trained 1,516 models including refits, without counting the references. The 30 Plateau tasks used a separate evaluation pack. The [reference scores](results/reference-scores.jsonl) refit the Transfer and Plateau selections beside their references on a third pack.

The namespace change preserved the original task seeds and measurements. Each record now uses `suite.family.slug`. Because the task ID is part of the lock, the published sessions and their corresponding refits carry matching new receipts. [Protocol aliases](results/legacy-protocols.json) preserve existing sessions and packs for unchanged tasks at exact, reviewed source and configuration fingerprints. They cover the 220 tasks outside Architecture Search and the 20 tasks of its first version. We added each alias only after the old and new code produced identical data, test draws and initial weights. The 220 current tasks also reproduced one full training run exactly. The separate scoring digest identifies the rules for new sessions. Changing training settings or model code invalidates the affected receipts.

The [code search](search/perf/dnn/support-search.md) and [playbook interaction](interactions/quality/dnn/playbook-scale.md) tasks use the same [synthetic generator](recsys.py) with independent seeds. Each training set has 1,536 queries, each validation or test draw 512. Relevance depends on latent lexical and semantic matches and random choice noise. Scores vary in scale by query. The validation split emphasizes lexical scores while test emphasizes semantic scores. This tests scale sensitivity without requiring an external corpus or cached embeddings.

The current calibration changes all 50 Diagnosis and 40 Interactions protocols. Start new sessions and provision fresh packs for those suites. The new evaluator code preserves the original three-seed path for every other suite. Exact source aliases retain 150 unaffected current tasks and 20 retired Search workloads. The final calibration also preserves the first-pass receipts for 42 unchanged Diagnosis and 37 unchanged Interactions designs. No pre-calibration Diagnosis or Interactions receipt is accepted for a current run. Compare policies only on matching protocols.

The control starts from scratch and samples seven distinct alternatives uniformly without replacement using a fixed per-task seed. This exhausts the supplied choices on 20 tasks across Architecture Search and Transfer. Each Plateau task has at least 100 untried choices after eight trials. To reproduce the Plateau control use `python -m benchmark.autoresearch.control --suite plateau --pack PACK --out NEW_FOLDER`.

Compare continuations with policies that share the same four starting trials. The published eight-trial control has a different starting history and cannot serve as that comparison. Model development included validation checks. These controls are descriptive. Use multiple independent rounds, precommit the procedure and report coverage and results by family.

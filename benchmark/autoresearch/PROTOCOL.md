# Instinct AutoResearch evaluation protocol

[Overview](README.md) · [V2 tasks](v2/README.md) · [V3 tasks](v3/README.md)

## Unit of evaluation

A task fixes an input contract, a trainable model family, a budget and a target metric. Each session tests one research policy on that task. Record who proposed each architecture, the version of the agent, its reasoning and tool budgets, and all failed trials. Run multiple independent sessions before comparing agents. Keep related tasks together when estimating uncertainty across data sources.

### Model families and data

| Family | Architectural requirements | Evidence |
|---|---|---|
| [GR](recsys.py) | Learn a normalized distribution over eight groups and eight conditional slots. Rank all 64 items using the joint score. | Simulated event streams isolate calendar signals, mixed intent, time gaps and catalog changes. |
| [DNN](recsys.py) | Retain learned neural scoring over the provided fields or each candidate in the slate. | One case uses [Instinct assets](../../modelgrove/assets) with repositories held out as groups. The remaining nine use simulated click or choice data. |
| [SLM](language.py) | A small neural decoder consumes the complete observed prefix and predicts one target. Compare recurrent, convolutional, attention and other learned mixers. | Six tasks use 12 scikit-learn Python source files grouped by package and split. Files are disjoint, although short prefixes can recur. Fourteen controlled tasks test memory, routing and order. |
| [Vision](vision.py) | Preserve the supplied scan or scene and the output resolution or label vocabulary. | Nine tasks partition the [UCI optical digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) into 999/399/399 rows before processing. Six use procedural scenes. |
| [Tabular, temporal and sets](structured.py) | Respect the feature and time horizon contracts. A set model must be invariant to element order. | Wine, Diabetes and Breast Cancer come from [scikit-learn datasets](https://scikit-learn.org/stable/datasets/toy_dataset.html). Preprocessing fits on training data. The other twelve tasks use controlled simulations. |

The data include shared sources and different levels of difficulty. Synthetic tasks measure specific inductive biases. The supplied rules can favor a particular architecture. Results on these tasks alone cannot establish production gains.

## Participant and operator roles

1. The operator fixes a checkout, CPU environment and task list, then provisions a single private V3 pack for the round. Keep its digest independently. Use a fresh pack for each future round. Reusing a public generator still tests generalization to a different draw of those mechanisms.
2. Give the agent only the output of `export`. It includes development arrays, a model file, the task specification and submission rules. Keep the generation code, test arrays, results and session files on the operator side. The agent may inspect training data and use validation feedback. Never update weights on validation examples.
3. Record a hypothesis before every trial. For example, predict which failure mode a gate should address and what would falsify that prediction. Submit a complete set of choices or a reviewed model file. An agent may adapt after each validation result.
4. Charge every submitted trial, including duplicates and failed fits. A malformed CLI invocation before submission does not start a trial. Trial 1 is the fixed starter. At most seven other submissions are allowed. The operator controls the session log, environment and external task budget.
5. Commit one eligible model per task before viewing any final scores. Record the lock receipt outside the session file. The default maximizes validation gain, breaking ties in favor of the earlier trial. A participant may explicitly pick another eligible model or retain the starter.
6. The evaluator refits the selected model and baseline on the same three new seeds and the original training data. Reuse the identical fit if the starter is selected. Run the final evaluation once per committed submission after all participants have locked. Record unsuccessful or incomplete sessions in coverage statistics.

### Trust boundary

The JSON architecture path calls only bundled model builders. A custom submission defines `build(task)` and returns a PyTorch module with the original output shape. The operator must check that it uses legitimate trainable layers, observes the family contract and uses no external state, fitted lookup data, generator shortcuts, hidden label access or unregistered model weights.

**Python submissions execute in the evaluator process.** The local harness assumes trusted, reviewed code. Resource limits and lock digests guard against mistakes, but cannot isolate arbitrary Python or authenticate a file controlled by a participant. Run untrusted agents on separate machines and allow only the JSON track until a model has passed independent review. Keep evaluation files outside the participant environment. For formal comparisons report the choice-only and open-code tracks separately.

## Fixed resources

- CPU reference environment uses Linux x86-64, Python 3.12 and the [pinned CPU dependencies](requirements.txt). One PyTorch thread, deterministic algorithms and no accelerators.
- Use AdamW with a fixed task learning rate, weight decay 0.01, gradient norm clipping at 1 and 64 examples per update, sampled with replacement. Each task uses the same number of updates for all models. Check the task page for the exact count. Classification and ranking minimize cross entropy. Regression minimizes mean squared error.
- One fit has a six-second process CPU limit, including construction, training and inference. Data preparation runs before this timer. Each architecture has at most 200,000 scalar parameter and registered buffer elements. The model must have trainable parameters. Do not change model size between training and inference.
- The two validation seeds are 209 and 331. A dedicated sampler generator keeps batches aligned across architectures. For V2, refit seeds are 1103, 1301 and 1453. V3 samples independent refit seeds and holds them inside the private pack.
- A V3 pack contains an NPZ test workload per task and a manifest of sample seeds, model seeds, protocol identifiers and file checksums. The pilot used one pack to test the full process. Its hash is recorded in the results. New draws should differ. The generator families and public source datasets remain discoverable. Private draws alone cannot prevent prior familiarity with the task.

## Metrics

For each model compute the mean of the per-seed scores. Higher accuracy and NDCG@10 are better. Lower log loss in nats and RMSE are better. NDCG uses a single relevant target, a discount of `1 / log2(rank + 1)` through rank ten, and zero beyond. Stable candidate order breaks ties.

**Quality** uses the signed difference from the starter, reversing subtraction for losses. A negative value is a regression. Report each metric separately.

**Performance** uses the fraction of model elements saved, `1 − selected_size / starter_size`. A reduction counts only when mean accuracy or NDCG drops by at most 0.02 absolute, or mean RMSE or log loss increases by at most 5% relative. Apply the gate again at test time. Report a failed gate as a failure with missing size credit. These tasks measure compactness. CPU times are diagnostics and include machine-dependent overhead.

The study records first-edit gain, the best eligible gain through each trial, mean of that curve through trial eight, failed attempts, and held-out paired gains. Early stops carry the best result through unused slots. The three test pairs share examples. The number of positive paired quality differences measures seed consistency, including on size tasks. It is insufficient for a significance claim. Avoid averaging raw losses, ranking metrics and size fractions into one score.

## Published reference

[Search records](results/search.jsonl) contain the 560 proposals, 1,120 validation fits, seed-level losses, model sizes, CPU times, lock summaries and receipts. [Final records](results/refits.jsonl) contain 210 pairs of test scores and the corresponding selection receipts. Twelve tasks retained the starter, so those 36 identical fits were reused. The full control trained **1,504 models** including refits.

The control samples seven distinct alternatives uniformly without replacement using a fixed per-task seed. In 20 of the 70 tasks this exhausts the eight supplied settings. On those tasks discovery speed and open-code extensions deserve particular attention. Repeated configurations consume an invalid slot in the fixed study. Independent replicates require a separate preregistered study.

Model and task development included checking validation behavior. The controls are descriptive. To evaluate an adaptive research agent, compare it against equal-budget random search and its own precommitted proposals, enforce fresh independent rounds and report results by family. No participant model was tested for this release.

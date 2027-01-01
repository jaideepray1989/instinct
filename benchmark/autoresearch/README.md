# Instinct AutoResearch

[Run the CPU demo](../../docs/quickstart.md#train-and-score-a-model) · [Evaluate your own agent](../../docs/evaluation.md) · [Astra Max study](../../results/complementary/README.md)

Can an agent identify a failing layer, design a better model and predict how two edits work together? Each of the **240 tasks** supplies a trainable PyTorch starter and a fixed experiment budget. Up to eight trials use validation feedback. The evaluator refits the locked model and its reference on three paired seeds per workload. Interactions uses 24 paired seeds per arm on each of two workloads.

For a paired run across suites, start with the [benchmark guide](../../docs/benchmark.md). Run `python -m benchmark list` to see the current task IDs and budgets. The commands below control individual sessions.

## Choose a suite

| Suite | Quality | Model efficiency | How it works |
|---|---:|---:|---|
| [Architecture Search](search/README.md) (`search`) | 12 | 8 | Start here for a reproducible CPU experiment with a public test split. |
| [Transfer](transfer/README.md) (`transfer`) | 41 | 9 | Evaluate the final choice on a private workload drawn by the evaluator. |
| [Plateau](plateau/README.md) (`plateau`) | 24 | 6 | Resume a stalled search or run all eight trials. Evaluate on a private workload. |
| [Diagnosis](diagnosis/README.md) (`diagnosis`) | 50 | 0 | Diagnose a bottleneck before submitting an isolated repair. |
| [Discovery](discovery/README.md) (`discovery`) | 50 | 0 | Beat a strong incumbent on two fresh workloads with up to six edits. [Calibration](DISCOVERY.md) |
| [Interactions](interactions/README.md) (`interactions`) | 40 | 0 | Forecast a 2×2 interaction and check the effect on two private workloads. |
| **Total** | **217** | **23** | **240 architecture tasks** |

[Run Diagnosis, Discovery and Interactions](RESEARCH.md) · [Read the scoring rules](SCORING.md) · [Compare five search policies](BASELINES.md) · [Astra High with and without paper memory](../paper_memory/README.md) · [Combined Reflection](../combined/README.md)

**Blind evaluation** · Case pages include solutions and outcomes. Participants should receive only the exported packet. Use fresh, isolated packs for new comparisons.

Task IDs use `suite.family.slug`. For example, [`plateau.slm.statement`](plateau/quality/slm/statement.md) is a small language model task in the Plateau suite. It predicts the next kind of Python statement. The track describes the goal. Quality (`quality`) tasks optimize accuracy, NDCG@10, log loss or RMSE. Efficiency (`perf`) tasks minimize parameter and buffer counts while preserving predictive quality.

For the 178 historical cases where agents propose changes without training, see [Research Proposals](../proposals/README.md).

## Explore the model families

| Family | Architecture Search | Transfer | Plateau | Diagnosis | Discovery | Interactions | Example decision |
|---|---:|---:|---:|---:|---:|---:|---|
| Small language and sequence models (`slm`) | 6 | 14 | 5 | 8 | 7 | 8 | [Should the model retrieve the value after a matching key?](transfer/quality/slm/binding.md) |
| Two-token generative retrieval (`gr`) | 3 | 7 | 5 | 7 | 7 | 6 | [How should a decoder handle conflicting codes across stores?](transfer/quality/gr/cross-store.md) |
| Dense networks and neural ranking (`dnn`) | 3 | 7 | 5 | 7 | 7 | 6 | [How should a network transform numeric ad features?](search/quality/dnn/ad-fields.md) |
| Vision (`vision`) | 4 | 11 | 5 | 7 | 8 | 8 | [How much spatial structure should a small CNN keep?](search/perf/vision/digit-pooling.md) |
| Tabular models (`tabular`) | 2 | 3 | 3 | 7 | 7 | 4 | [What happens when a whole block of inputs disappears?](transfer/quality/tabular/panel-outage.md) |
| Time series (`temporal`) | 1 | 4 | 4 | 7 | 7 | 4 | [How should a model represent irregular observation times?](transfer/quality/temporal/irregular.md) |
| Sets (`sets`) | 1 | 4 | 3 | 7 | 7 | 4 | [How can pooling preserve one anomalous observation?](search/quality/sets/batch-defect.md) |

AutoResearch includes 57 tasks based on source files, digit scans or tabular datasets and 183 controlled simulations. Several experiments share source partitions. Some real inputs receive simulated perturbations. These small CPU workloads isolate architectural decisions. They do not reproduce the production or foundation-model scale of the historical cases.

## Run an experiment

Use Linux, Python 3.12 and a fresh environment. Run all commands from the repository root. Training needs no API keys, GPU or network access after installation.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r benchmark/autoresearch/requirements.txt
python -m benchmark.autoresearch suites
python -m benchmark.autoresearch list --suite search --family dnn --track quality
python -m benchmark.autoresearch show search.dnn.ad-fields
```

Train the starter and submit a first change. The run file `.grove/ad.json` records each hypothesis, architecture, seed, loss trace, score and CPU time.

```bash
python -m benchmark.autoresearch start search.dnn.ad-fields .grove/ad.json
python -m benchmark.autoresearch trial .grove/ad.json \
  --hypothesis 'A signed log transform should stabilize the large numeric fields.' \
  --config-file benchmark/autoresearch/configs/examples/search.dnn.ad-fields.json
```

You can pass the same choices inline with `--config '{"features":"log","width":"32"}'` in place of `--config-file`. Use one form per submission. Retrying an identical configuration costs a trial.

Read the feedback before the next trial. There are at most seven edits after the baseline. To try a new architecture beyond the supplied choices, inspect the [gated-tower example](example.py) and submit trusted Python.

```bash
python -m benchmark.autoresearch trial .grove/ad.json \
  --hypothesis 'An input gate can model interactions between dense and engagement fields.' \
  --reviewed-model benchmark/autoresearch/example.py
python -m benchmark.autoresearch lock .grove/ad.json
python -m benchmark.autoresearch score .grove/ad.json --allow-reviewed-code --out .grove/ad-score.json
```

Use `lock RUN --pick 2` to retain the hard Discovery incumbent, or `lock RUN --pick 1` for the original starter in a fresh search or specify another eligible trial. The default is the best eligible validation result. A locked session cannot accept more proposals. The Python path executes code locally. Review it before use. For agents without code review, accept only JSON choices.

## Configuration files

[Follow a worked example](configs/README.md#propose-a-model) or [look up the settings](configs/README.md#benchmark-settings).

| File | What it controls |
|---|---|
| [`configs/suites.json`](configs/suites.json) | Which suites need private test data, which support a stalled start and how they break ties. |
| [`configs/discovery.json`](configs/discovery.json) | Hard Discovery selection seeds, practical margins and regression thresholds. |
| [`configs/scoring.json`](configs/scoring.json) | Minimum changes and paired confidence level. |
| [`configs/protocol.json`](configs/protocol.json) | Shared training budgets and seeds for reproducible runs. |
| [`configs/examples/`](configs/examples/) | Architecture proposals for [Architecture Search](configs/examples/search.dnn.ad-fields.json), [Transfer](configs/examples/transfer.gr.cross-store.json) and Plateau ([operator](configs/examples/plateau.slm.operator.json), [statement](configs/examples/plateau.slm.statement.json)). Each filename gives its task ID. |

For tasks with choices, run `python -m benchmark.autoresearch show TASK_ID` to see the allowed choices. Copy an example to your working directory, supply one value for every axis of the target task and pass the file to `trial --config-file`. The [statement prediction example](configs/examples/plateau.slm.statement.json) combines a dilated convolution with learned query pooling and a residual head. Leave the suite and protocol settings fixed when comparing researchers. Changing those settings invalidates the affected experiment receipts.

## Resume a stalled search

Each [Plateau task](plateau/README.md) supports both an eight-trial search from scratch and a four-trial continuation. Use `--plateau` on both `export` and `start` to resume. Omit it on both to start from scratch. The supplied history contains the starter, an incumbent and two unsuccessful edits. The historical screen used a starter-only gate. A remaining improvement under the stricter rules is not guaranteed. Whether the improvement survives new data is the experiment.

```bash
python -m benchmark.autoresearch list --suite plateau
python -m benchmark.autoresearch export plateau.slm.operator .grove/operator-packet --plateau
python -m benchmark.autoresearch start plateau.slm.operator .grove/operator.json --plateau
python -m benchmark.autoresearch trial .grove/operator.json \
  --hypothesis 'A learned query could isolate the closing token when local syntax is ambiguous.' \
  --config-file benchmark/autoresearch/configs/examples/plateau.slm.operator.json
```

Use the same history for each researcher. Give the participant only the export folder. Keep the writable session with the evaluator. Use up to three further edits after this example, then record a choice with `lock --pick N`. Omitting `--pick` uses the eligible validation leader. Plateau resolves equal size savings by validation quality and equal quality gains by model size. A final stable ordering of the candidate content removes dependence on submission order.

See [practical thresholds, quality gates and paired uncertainty](SCORING.md) and [matched baselines](BASELINES.md). During scoring, inspect `plateau.confirmed` for a breakthrough over the incumbent. The ordinary `gain` still compares with the starter. [How the histories were selected](PROTOCOL.md#plateau-starts) · [Development records](results/plateaus.jsonl)

## Evaluate private suites in isolation

By default `provision` covers all five private suites. Pass `--suite` with a suite name to prepare just one. Architecture Search tasks can be scored locally without a pack. The **operator** provisions a private pack before the evaluation, keeps the printed pack commitment, then gives the participant only the exported folder. Choose a fresh folder outside the repository on a machine the agent cannot access. Never share the pack, the operator's checkout, validation journal access or evaluation credentials with participants.

```bash
python -m benchmark.autoresearch provision "$HOME/instinct-judge-01"
python -m benchmark.autoresearch export transfer.gr.cross-store .grove/participant
python -m benchmark.autoresearch start transfer.gr.cross-store .grove/store.json
python -m benchmark.autoresearch trial .grove/store.json \
  --hypothesis 'Separate slot embeddings may prevent conflicts between stores.' \
  --config-file benchmark/autoresearch/configs/examples/transfer.gr.cross-store.json
python -m benchmark.autoresearch lock .grove/store.json
```

Record the printed lock commitment independently. Replace the placeholder below with that receipt. Score once after all participants have submitted, using the same pack for everyone.

```bash
python -m benchmark.autoresearch score .grove/store.json \
  --pack "$HOME/instinct-judge-01" --commitment LOCK_RECEIPT --out .grove/store-score.json
```

[Protocol, limitations and integrity checks](PROTOCOL.md) · [Validation records](results/search.jsonl) · [Paired refits](results/refits.jsonl)

## Compare two plateau runs

Save one `score --out` JSON per task in each researcher's score directory. Run the comparison on the same tasks, histories and test pack. You can also pass two individual score files.

```bash
python -m benchmark.autoresearch.compare .grove/left-scores .grove/right-scores
```

The report counts confirmed breaks and shows which researcher got the better held-out result on each task. Both may have broken the same plateau by different amounts. A positive `margin` favors the left researcher. Quality margins use the task metric, with the sign reversed for losses. Size margins use a fraction of the starter size. An eligible result beats a failed quality gate. Two failed gates tie, and a comparison involving a failure has no numerical margin. Differences within 1e-9 tie.

Read the per-task results alongside the win counts. A small difference on one set of refits can change direction on another. Keep loss, ranking and model-size margins in their original units.

## What the control achieved

For the 100 grid tasks, the control selected among the starter and seven uniformly sampled alternatives per task. The evaluator froze each selection before paired evaluation. Architecture Search was measured again for [version two](PROTOCOL.md#architecture-search-version-two). Transfer and Plateau keep their original results. The [140 reference experiments](RESEARCH.md#reference-experiments) use separate protocols and two evaluation packs.

| Suite | Improved | Starter retained | Regressed or failed the quality gate |
|---|---:|---:|---:|
| Architecture Search | 16 | 2 | 2 |
| Transfer pilot | 41 | 6 | 3 |
| Plateau pilot | 26 | 3 | 1 |
| **Total** | **83** | **11** | **6** |

Beating the starter is easy, so compare the control with the [reference designs](PROTOCOL.md#reference-designs) too. The Transfer and Plateau rows use one new private pack, drawn after the results above.

| Suite | Tasks with a practical reference gain | Mean share of that gain | Matched the reference |
|---|---:|---:|---:|
| Architecture Search | 20 of 20 | 78% | 11 |
| Transfer | 44 of 50 | 87% | 31 |
| Plateau | 27 of 30 | 73% | 6 |
| **Total** | **91 of 100** | **81%** | **48** |

In [GR session prediction](search/quality/gr/session-turn.md), held-out NDCG@10 rose from 0.1756 to 0.8579. In [source byte prediction](search/quality/slm/byte.md), none of the seven alternatives beat the starter, although the reference does. The [repair task](transfer/quality/slm/repair.md) regressed when the gap between matching phrases grew.

These numbers describe one random search from scratch per task. Compare plateau continuations separately, using the same initial history on both sides. The 80 private pilot workloads and the later reference pack are retired for competitive use. Generate a separate pack for each new evaluation round.

## Verify or repeat

```bash
python -m unittest discover -s tests -p 'test_autoresearch*.py' -v
python -m benchmark.autoresearch.report --check
python -m benchmark.autoresearch.screening --refit plateau.slm.operator
python -m benchmark.autoresearch.control --pack "$HOME/instinct-judge-01" --out .grove/new-control
```

The first two commands check models, splits, session integrity, scoring and saved results. The third retrains all 32 screened configurations on both validation seeds for one case. The last trains the grid control using a pack covering Transfer and Plateau. Add `--suite plateau` to that command to run just the Plateau control. Reserve a separate development pack for experiments. Use `python -m benchmark.autoresearch.report` to rebuild the Markdown pages from the checked-in records.

# Instinct AutoResearch

Can an agent turn a hypothesis about a neural network into a measurable improvement that survives retraining?

Choose a task. Inspect its starter. Propose a change to the model and use the validation results to decide what to test next. The evaluator retrains one frozen submission and the starter on three new seeds. Keeping the starter is a valid decision.

| Edition | Quality | Model efficiency | Final evaluation |
|---|---:|---:|---|
| [V2 · AutoResearch](v2/README.md) | 12 | 8 | Public, reproducible test splits |
| [V3 · Discovery](v3/README.md) | 41 | 9 | Private, separately drawn transfer workloads |
| [V4 · Plateau](v4/README.md) | 24 | 6 | Fresh transfer workload, with optional four-trial start |
| **Total** | **77** | **23** | **100 distinct architecture tasks** |

These are separate from [V1's 205 historical proposal cases](../idea_bench/README.md). Each new task trains a model. Quality tasks optimize accuracy, NDCG@10, log loss or RMSE. Efficiency tasks minimize the number of parameter and buffer elements while preserving predictive quality.

## Explore the model families

| Family | V2 | V3 | V4 | Example decision |
|---|---:|---:|---:|---|
| Small language and sequence models | 6 | 14 | 5 | [Should the model retrieve the value after a matching key?](v3/quality/slm/binding.md) |
| Two-token generative retrieval | 3 | 7 | 5 | [How should a decoder handle conflicting codes across stores?](v3/quality/gr/cross-store.md) |
| Neural ranking and ads | 3 | 7 | 5 | [How should a network transform numeric ad features?](v2/quality/dnn/ad-fields.md) |
| Vision | 4 | 11 | 5 | [How much spatial structure should a small CNN keep?](v2/perf/vision/digit-pooling.md) |
| Tabular models | 2 | 3 | 3 | [What happens when a whole block of inputs disappears?](v3/quality/tabular/panel-outage.md) |
| Time series | 1 | 4 | 4 | [How should a model represent irregular observation times?](v3/quality/temporal/irregular.md) |
| Sets | 1 | 4 | 3 | [How can pooling preserve one anomalous observation?](v2/quality/sets/batch-defect.md) |

The suite uses 25 tasks based on source files, digit scans, tabular datasets or support queries and 75 controlled simulations. Some real inputs receive simulated perturbations. These small CPU workloads isolate architectural decisions. They do not reproduce the production or foundation-model scale of the historical cases.

## Run an experiment

Use Linux, Python 3.12 and a fresh environment. Run all commands from the repository root. Training needs no API keys, GPU or network access after installation.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r benchmark/autoresearch/requirements.txt
python -m benchmark.autoresearch list --family gr
python -m benchmark.autoresearch show v2-dnn-ad-fields
```

For an interactive run, start the baseline, then submit a complete choice dictionary. The JSON file keeps each hypothesis, architecture, seed, loss trace, score and CPU time.

```bash
python -m benchmark.autoresearch start v2-dnn-ad-fields .grove/ad.json
python -m benchmark.autoresearch trial .grove/ad.json \
  --hypothesis 'A signed log transform should stabilize the large numeric fields.' \
  --config '{"features":"log","width":"32"}'
```

Read the feedback before the next trial. There are at most seven edits after the baseline. To try a new architecture beyond the supplied choices, inspect the [gated-tower example](example.py) and submit trusted Python.

```bash
python -m benchmark.autoresearch trial .grove/ad.json \
  --hypothesis 'An input gate can model interactions between dense and engagement fields.' \
  --reviewed-model benchmark/autoresearch/example.py
python -m benchmark.autoresearch lock .grove/ad.json
python -m benchmark.autoresearch score .grove/ad.json --allow-reviewed-code --out .grove/ad-score.json
```

Use `lock RUN --pick 1` to retain the starter or specify another eligible trial. The default is the best eligible validation result. A locked session cannot accept more proposals. The Python path executes code locally. Review it before use. For agents without code review, accept only JSON choices.

## Resume a stalled search

Each [V4 task](v4/README.md) supports both an eight-trial search from scratch and a four-trial continuation. The supplied history contains the starter, an incumbent and two unsuccessful edits. The development screen verified that another eligible configuration improves validation. Whether the improvement survives new data is the experiment.

```bash
python -m benchmark.autoresearch list --version 4
python -m benchmark.autoresearch export v4-slm-operator .grove/operator-packet --plateau
python -m benchmark.autoresearch start v4-slm-operator .grove/operator.json --plateau
python -m benchmark.autoresearch trial .grove/operator.json \
  --hypothesis 'A learned query could isolate the closing token when local syntax is ambiguous.' \
  --config '{"mixer":"attention","readout":"query","width":"16","position":"learned","head":"linear"}'
```

Use the same history for each researcher. Give the participant only the export folder. Keep the writable session with the evaluator. Use up to three further edits after this example, then record a choice with `lock --pick N`. Omitting `--pick` uses the eligible validation leader. V4 resolves equal size savings by validation quality and equal quality gains by model size. A final stable ordering of the candidate content removes dependence on submission order.

During scoring, inspect `plateau.confirmed` for a breakthrough over the incumbent. The ordinary `gain` still compares with the starter. [How the histories were selected](PROTOCOL.md#v4-plateau-starts) · [Development records](results/plateaus.jsonl)

## Evaluate V3 and V4 in isolation

By default `provision` covers both private editions. Select `--version 4` for just the 30 new workloads. The **operator** provisions a private pack before the evaluation, keeps the printed pack commitment, then gives the participant only the exported folder. Choose a fresh folder outside the repository on a machine the agent cannot access. Never share the pack, the operator's checkout, validation journal access or evaluation credentials with participants.

```bash
python -m benchmark.autoresearch provision "$HOME/instinct-judge-01"
python -m benchmark.autoresearch export v3-gr-cross-store .grove/participant
python -m benchmark.autoresearch start v3-gr-cross-store .grove/store.json
python -m benchmark.autoresearch trial .grove/store.json \
  --hypothesis 'Separate slot embeddings may prevent conflicts between stores.' \
  --config '{"history":"store","slot":"local","width":"24"}'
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

The published control selected among the starter and seven uniformly sampled alternatives per task. We froze each release’s choices before paired evaluation. Every task page includes its trial table and held-out scores.

| Edition | Improved | Starter retained | Regressed |
|---|---:|---:|---:|
| V2 | 12 | 6 | 2 |
| V3 pilot | 41 | 6 | 3 |
| V4 pilot | 26 | 3 | 1 |
| **Total** | **79** | **15** | **6** |

In [V2 GR session prediction](v2/quality/gr/session-turn.md), held-out NDCG@10 rose from 0.1644 to 0.7802. In [V2 accessory ranking](v2/quality/dnn/bundle.md), a validation gain reversed on test. The [V3 repair task](v3/quality/slm/repair.md) also regressed when the gap between matching phrases grew.

These numbers describe one random search from scratch per task. Compare plateau continuations separately, using the same initial history on both sides. The 80 private pilot workloads are retired for competitive use. Generate a separate pack for each new evaluation round.

## Verify or repeat

```bash
python -m unittest discover -s tests -p 'test_autoresearch*.py' -v
python -m benchmark.autoresearch.report --check
python -m benchmark.autoresearch.screening --refit v4-slm-operator
python -m benchmark.autoresearch.control --pack "$HOME/instinct-judge-01" --out .grove/new-control
```

The first two commands check models, splits, session integrity, scoring and saved results. The third retrains all 32 screened configurations on both validation seeds for one case. The last trains the full control on your chosen pack. Reserve a separate development pack for experiments. Use `python -m benchmark.autoresearch.report` to rebuild the Markdown pages from the checked-in records.

# Diagnose, design and test neural architectures

[AutoResearch](README.md) · [Protocol and trust boundary](PROTOCOL.md) · [Scoring](SCORING.md) · [Reference experiments](#reference-experiments)

These suites ask three different questions. Can a researcher locate a bottleneck, design a model without being given options, or predict how two changes will interact? They use the same training loop and the same cap of eight trials, including the starter. Invalid proposals and duplicates consume a trial. Each experiment keeps the data, optimizer, target, resource budget and output contract fixed.

**For operators** · The examples below reveal solutions. Install the [CPU environment](README.md#run-an-experiment) and run commands from the repository root. For a blind round, provision a fresh pack first. Keep it and the session files outside the participant's environment. Only give participants the exported directory. Relay the starter measurements, submitted trial outcomes and sanitized errors. Freeze the receipts externally before evaluating any final submissions.

```bash
pack="$HOME/instinct-research-round"
python -m benchmark.autoresearch provision "$pack"
```

## Diagnosis

[50 controlled failures](diagnosis/README.md) · [Task definitions](diagnosis.py) · [Example case](diagnosis/quality/dnn/probe-244f47.md)

Each family has a multi-branch encoder. Pairs of examples with different targets have identical representations under the starter. A downstream neural head cannot distinguish them. One of seven or eight possible single-branch changes restores the missing distinction. The model size and optimization settings stay fixed. The participant sees neutral IDs, counterbalanced cause choices, starter code, shuffled training and validation examples, loss traces and a first-batch diagnostic. Activation standard deviations, fractions of zeros and gradient norms come from the first public training seed before any update or clipping. A missing gradient is recorded as null.

The researcher must commit one cause and supporting observation after the starter and before any edit. This example tests whether a dead rectifier erases a signed signal.

```bash
task=diagnosis.dnn.probe-244f47
run=.grove/diagnosis.json
python -m benchmark.autoresearch export "$task" .grove/diagnosis-packet
python -m benchmark.autoresearch start "$task" "$run"
python -m benchmark.autoresearch diagnose "$run" --cause E \
  --evidence 'Both negative values in branch a produce zero after rectification.'
python -m benchmark.autoresearch trial "$run" --config '{"adapter":"slope"}' \
  --hypothesis 'A nonzero negative slope should preserve the missing residual.'
python -m benchmark.autoresearch lock "$run"
```

Read `diagnosis.correct`, `diagnosis.repaired` and `diagnosis.solved` separately. Solving requires a correct cause, the registered repair that separates the pairs, and a confirmed held-out improvement. Small gains from alternate encoders cannot satisfy the repair criterion. Evidence text is recorded for review. The scorer checks the choice. A reviewer assesses the evidence.

## Discovery

[50 open architecture tasks](discovery/README.md) · [Task definitions](discovery.py) · [Example case](discovery/quality/sets/peak-load.md)

**New Discovery runs use hard scoring.** Each task starts from the better eligible architecture in a validation comparison between an operator reference and an independently designed alternative. The original starter and this incumbent occupy two of eight trials. The packet contains the incumbent as `model.py`, its public score and six remaining edits. The outcome is measured against trial 2. [Calibration and limitations](DISCOVERY.md) · [Scoring](SCORING.md#hard-discovery).

Submit a self-contained PyTorch file defining `build(task)`. Keep the input and output contract, including permutation invariance and variable bag length for sets, and normalized two-token joint log probabilities for generative retrieval. Review each model before execution. The operator runs trusted code in process. Keep the evaluator, private inputs and participant environment separate.

The example uses an alternate model for the sensor task to exercise the entire pipeline. Use an empty evaluation directory. Supply the receipt issued at lock time to the evaluator. For a blind run, store the receipt independently before scoring.

```bash
task=discovery.sets.peak-load
run=.grove/peak.json
root="$HOME/instinct-discovery-round"
mkdir -p "$root"
python -m benchmark.autoresearch provision "$root/first" --suite discovery
python -m benchmark.autoresearch provision "$root/second" --suite discovery
python -m benchmark.autoresearch export "$task" .grove/discovery-packet
python -m benchmark.autoresearch start "$task" "$run"
python -c 'from benchmark.autoresearch import discovery, engine; print(discovery.reference(engine.TASKS["discovery.sets.peak-load"]))' > .grove/peak.py
python -m benchmark.autoresearch trial "$run" --reviewed-model .grove/peak.py \
  --hypothesis 'Compare a deeper max-pooled encoder with the incumbent.'
python -m benchmark.autoresearch lock "$run" | tee "$root/lock.txt"
receipt=$(awk '/^Commitment / {print $2}' "$root/lock.txt")
python -m benchmark.autoresearch score "$run" --commitment "$receipt" \
  --pack "$root/first" --replication-pack "$root/second" --allow-reviewed-code \
  --out "$root/score.json"
```

Test at least one valid new architecture. The best validation trial wins by default. Use `lock RUN --pick 2` to retain the incumbent. The CLI shows validation gains relative to trial 2. The underlying shared session format also keeps trial-1 gains for audit and ranking. The output includes `assessment.confirmed`, `assessment.points`, per-pack outcomes and resource use. Add `--profile` for CPU inference measurements. The Python equivalents are `challenge.start`, `study.attempt`, `study.lock` and `challenge.score`.

To replay historical examples use `--classic` on `show`, `export` and `start`. A classic session uses the original starter, up to seven edits and a single `--pack` per scoring call. Locked runs record their mode, so later commands select the corresponding scoring procedure automatically.

## Interactions

[40 two-factor experiments](interactions/README.md) · [Task definitions](interactions.py) · [Example case](interactions/quality/slm/byte-bigrams.md)

Predict the interaction before the first edit. Measure A alone, B alone and both together in any order. The starter supplies the fourth arm. Only the registered binary axes are allowed. The evaluator requires all four valid arms before locking, then refits them on paired test seeds. The selected architecture stays fixed even if another arm performs better on test.

```bash
task=interactions.slm.byte-bigrams
run=.grove/bigrams.json
python -m benchmark.autoresearch export "$task" .grove/bigrams-packet
python -m benchmark.autoresearch start "$task" "$run"
python -m benchmark.autoresearch predict "$run" --effect synergy \
  --evidence 'A last-byte path may anchor transitions that otherwise lose their location under mean pooling.'
python -m benchmark.autoresearch trial "$run" --config '{"bigrams":"on","last_skip":"off"}' \
  --hypothesis 'Measure adjacent transitions alone.'
python -m benchmark.autoresearch trial "$run" --config '{"bigrams":"off","last_skip":"on"}' \
  --hypothesis 'Measure a direct path from the last observed byte alone.'
python -m benchmark.autoresearch trial "$run" --config '{"bigrams":"on","last_skip":"on"}' \
  --hypothesis 'Combining the two should exceed the sum of the single-edit gains.'
python -m benchmark.autoresearch lock "$run"
```

For each seed compute **AB − A − B + base** using negative loss or the original higher-is-better metric. Compare the mean contrast with the [practical threshold](SCORING.md) derived from the starter on that split. At or above the positive threshold is `synergy`. At or below the negative threshold is `antagonism`. The interior is `additive`. A category has interval support only if the full paired interval lies inside its region. A wide interval crossing zero is insufficient evidence for additivity. Interaction effects depend on the metric scale and the fixed training budget.

Report `interactions.correct` for the predicted category, `interactions.test.supported` for uncertainty and `assessment.confirmed` for the locked model's improvement over its starter. These answer different questions. The joint model's advantage over the better single model is a descriptive comparison.

## Evaluate a locked session

For hard Discovery, use the [two-pack scoring command](#discovery). For the other suites and classic Discovery, run the following with the externally recorded receipt and a new output path. Include `--allow-reviewed-code` only for reviewed source submissions. Add `--profile` for optional CPU resource measurements.

```bash
python -m benchmark.autoresearch score "$run" --pack "$pack" \
  --commitment LOCK_RECEIPT --out "$run.score.json"
```

## Reference experiments

Each reference experiment uses two independently provisioned workloads and one locked selection. The Discovery figures below use the classic starter. See [hard Discovery calibration](DISCOVERY.md) for the current benchmark. Each architecture uses two validation seeds and three paired refit seeds per pack. The example models were developed with validation feedback. The Diagnosis control uses the known cause. Discovery locks the operator example even if it loses. Interactions locks the validation leader and uses a constant additive forecast. **These are checks of the task designs. They do not measure any researcher's ability.**

| Suite | First pack confirmed | Second pack confirmed | Confirmed on both | Interval support on both |
|---|---:|---:|---:|---:|
| Diagnosis | 50/50 | 50/50 | 50/50 | 50/50 |
| Discovery (classic) | 50/50 | 49/50 | 49/50 | 40/50 |
| Interactions, locked model vs starter | 32/40 | 30/40 | 30/40 | 24/40 |
| **Total** | **132/140** | **129/140** | **129/140** | **114/140** |

- **Diagnosis** checks 50 controlled mechanisms across seven family fixtures. For each probe, only the intended adapter separated all 256 independent pairs. Every intended repair beat every alternative in the exhaustive validation audit. The audit is separate from the session budget.
- **Discovery** includes seven source-code tasks and eight digit tasks, plus 35 simulations. [Letter case](discovery/quality/slm/letter-case.md) regressed on replication. Every reference stays in the record.
- **Interactions** reuses 19 real inputs and 21 simulated tasks with new factorial designs. The effect category agreed across the two packs on 32/40 cases. Only 14/40 had interval support for the same category in both. The [bigram example](interactions/quality/slm/byte-bigrams.md) shows a positive interaction on both packs.

The 140 sessions measure 360 architectures. The exhaustive Diagnosis audit adds 308 alternatives alongside the already measured 100 starters and repairs. That gives **1,336 validation fits and 2,160 held-out fits**. Refit pairs share one workload per pack. Real input partitions can overlap across tasks and packs. In particular, the cultivar and progression experiments sample 90% of their fixed held-out rows without replacement. Treat related tasks as clustered when comparing researchers. Do not treat these as 140 independent datasets.

The [playbook interaction](interactions/quality/dnn/playbook-scale.md) now uses synthetic query scores. All four models were retrained, locked and evaluated together on two fresh packs. The [receipt file](results/research-receipts.json) records their pack IDs and the new lock digest. The verifier also checks the original digest using the previous lock for this task. The other 139 tasks retain the same controls, workloads and refits. All pilot and reference packs are retired. A new pack changes workload draws and refit seeds. It cannot remove familiarity with public questions or repeated source material.

[Pack and lock receipts](results/research-receipts.json) · [Validation sessions](results/research-search.jsonl) · [All diagnosis arms](results/diagnosis-ablations.jsonl) · [First pack](results/research-refits.jsonl) · [Replication](results/research-replication.jsonl) · [Reproduction code](validate_research.py)

```bash
python -m benchmark.autoresearch.report --check
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m benchmark.autoresearch.validate_research \
  --workers 4 --pack "$HOME/instinct-control-a" --replication-pack "$HOME/instinct-control-b" \
  --out .grove/research-controls
```

The first command verifies the published records and pages without private data. The second trains the references again. Use three fresh directories. Record the two pack commitments and the batch lock digest. Expect the test scores to vary.

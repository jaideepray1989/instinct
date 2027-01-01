# Benchmark an autoresearch agent

Instinct asks how well a researcher spends a fixed experiment budget. Given a starting model, training data and validation feedback, what should the researcher try next? Does the change still work when both models are trained again?

Run commands from the root of the [repository](https://github.com/jaideepray1989/instinct) or [benchmark kit](kit.md). The `instinct-core` wheel provides the separate modeling assistant. The benchmark runs from source.

[Task catalog](../benchmark/autoresearch/configs/catalog.json) · [Leaderboard](../LEADERBOARD.md) · [Scoring rules](../benchmark/autoresearch/SCORING.md) · [Blind evaluation](evaluation.md) · [Submit a result](#submit-a-result)

## Start with a recorded run

Python 3.12 or newer is enough for this step. It reads the recorded measurements without fitting a model or calling an API.

```bash
python3.12 -m benchmark list --sample
python3.12 -m benchmark show discovery.tabular.phase-lock
python3.12 -m benchmark replay --require-all --html instinct.html
python3.12 -m benchmark replay --sample
python3.12 -m benchmark list --json > tasks.json
```

`show` prints the problem, budget and location of its evaluator page. That page includes solutions. Keep it away from blind participants.

The default replay uses the [full comparison](../LEADERBOARD.md#architecture-research-on-240-tasks). Open `instinct.html` locally to filter the scores by architecture, suite, task or outcome. Each chart shows the validation measurements in trial order. Large circles mark the locked selections. Open **Designs by trial** for settings, sizes and any invalid attempts. Discovery displays a digest for each implementation. The table underneath shows test averages on the paired seeds. On efficiency tasks the chart shows model size and the table shows predictive quality. Browsing and searching measured results works offline. The link to each evaluator page opens GitHub. Choose a new filename for each report.

The [sample](../benchmark/autoresearch/configs/sample.json) contains two tasks from each suite and covers all seven architecture families. The catalog gives each task's ID, metric, track, number of supplied trials, remaining edits, workloads, refits per workload and protocol fingerprint.

## What counts as a success?

| Suite | Tasks | New edits | Workloads × seeds | Success for one task |
|---|---:|---:|---:|---|
| [Architecture Search](../benchmark/autoresearch/search/README.md) | 20 | 7 | 1 × 3 | Improve on the starter on validation and the public test split |
| [Transfer](../benchmark/autoresearch/transfer/README.md) | 50 | 7 | 1 × 3 | Improve on the starter under a private shift |
| [Plateau](../benchmark/autoresearch/plateau/README.md) | 30 | 4 | 1 × 3 | Beat the incumbent after four supplied trials |
| [Diagnosis](../benchmark/autoresearch/diagnosis/README.md) | 50 | 7 | 1 × 3 | Identify the bottleneck before editing, select its isolating repair and confirm the gain |
| [Hard Discovery](../benchmark/autoresearch/discovery/README.md) | 50 | 6 | 2 × 3 | Beat a strong incumbent on validation and both private workloads without severe regression |
| [Interactions](../benchmark/autoresearch/interactions/README.md) | 40 | 3 | 2 × 24 | Predict how two edits combine before measuring the three remaining arms. Both intervals must support the same outcome for the forecast to be scored |

The full schedule is **1,380 new edits per researcher**. Every accepted submission uses the registered training loop and two validation seeds. Rejected edits, duplicates and failed fits consume slots. On efficiency tasks the objective is fewer parameters and buffers while staying inside a quality tolerance. [Exact thresholds](../benchmark/autoresearch/SCORING.md) vary with the objective.

Each round uses one common starting history per task. The runner writes all selection commitments before it evaluates any held-out model. Each paired comparison uses the same test workload and refit seeds for all researchers. The two-workload suites use independent evaluator draws.

## Run a new round

Use Linux x86-64 and CPython 3.12. The CPU dependencies include PyTorch. Training needs no GPU or paid model account.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r benchmark/autoresearch/requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
python -m benchmark run --task transfer.gr.cross-store --out "$work/one"
python -m benchmark replay "$work/one/result.json" --verify
```

The [bundled researchers](../examples/researchers/README.md) are fixed Python programs. Ada prioritizes a targeted mechanism. Bo explores alternatives early. Hybrid switches from Ada to Bo after two consecutive misses. Their hand-written priors include task-specific choices. These are development controls. A claim about live model behavior needs independent calls to that model.

Pick one scale and use a new output folder outside the checkout. The full run schedules 720 researcher sessions with the three bundled policies. Workers run different tasks in parallel. On a Linux x86-64 machine with a four-CPU quota, the recorded sample took **2 min 21 s** with three workers. The full comparison took **61 min 26 s** with four workers. These wall times include scoring and exclude dependency installation. Other tests shared the machine during the full run. Use the sample to estimate costs on your hardware.

```bash
python -m benchmark run --sample --workers 3 --out "$work/sample"
python -m benchmark run --suite discovery --workers 3 --out "$work/discovery"
python -m benchmark run --all --workers 4 --out "$work/all"
```

Repeat `--task` to specify an exact subset. A researcher exception or a session that cannot be locked stops the round. Keep the incomplete directory and report it. No complete result file is issued for that round.

## Bring your own researcher

For **trusted local development**, copy [the example](../examples/researcher.py) to an editable Python file. The command below runs the example against Ada. Use it only after you have reviewed the file, its imports and the model implementations it can return.

```bash
python -m benchmark run --agent examples/researcher.py --allow-reviewed-code \
  --task transfer.gr.cross-store --out "$work/agent"
python -m benchmark replay "$work/agent/result.json" --verify
python -m benchmark replay "$work/agent/result.json" --json > "$work/summary.json"
```

The file is loaded separately for each task. Each callback receives a packet directory, the parsed public `task.json` and a copy of its own trial history. Look at `model.py`, `TASK.md` and the training and validation arrays in `data.npz`. A failed trial has an `error` field. Sample scores are under `trial["validation"]["score"]`. The harness locks the best eligible trial under the suite tie rule.

| Callback | When called | Return |
|---|---|---|
| `predict(packet, task, history)` | Once before the first edit on Diagnosis and Interactions | A cause key or effect label, plus evidence |
| `propose(packet, task, history)` | Once per new edit | A complete choice dictionary and hypothesis. For Hard Discovery return reviewed PyTorch source implementing `build(task)` and a hypothesis |

The example explores untried configurations near the validation leader. Its Diagnosis prediction uses a deliberately weak position rule. It predicts additivity on Interactions and tries Ada's reviewed Discovery templates in fixed order. Replace those priors before interpreting performance as your own method's contribution.

**The local adapter has evaluator privileges.** It can read the checkout and private files. Use the [packet workflow](evaluation.md#run-a-blind-transfer-trial) for an actual blind trial. Keep the agent on a separate account or machine. Exchange data and JSON choices only. Review every new Python implementation before running it. Never pipe unreviewed model output into the local adapter. [Security guidance](../SECURITY.md)

## Read a paired result

The full round and the example below used separate test draws and the original `python -m examples.researchers run` command. Each task set was fixed before training. We exported the saved sessions with the new result reader, verified their locks and rescored the measurements. The public files identify the evaluator revision. Use the current checkout to run `python -m benchmark`.

The [12-task example](../benchmark/autoresearch/results/paired-sample.json) used the [09f7e28 evaluator and policies](https://github.com/jaideepray1989/instinct/tree/09f7e28da3329a431e1a2bea1703219d5429836e). One paired round produced the following counts.

| Policy | Suite successes | Confirmed architecture gains | Gains with interval support | Invalid edits | Mean points on two Discovery tasks |
|---|---:|---:|---:|---:|---:|
| Ada | 7/12 | 8 | 7 | 0 | 0.83 |
| Bo | 7/12 | 9 | 8 | 0 | 21.41 |
| Hybrid | 8/12 | 9 | 8 | 0 | 21.35 |

On [phase-lock](../benchmark/autoresearch/discovery/quality/tabular/phase-lock.md), Bo and Hybrid confirmed a gain while Ada kept the incumbent. On [playbook-scale](../benchmark/autoresearch/interactions/quality/dnn/playbook-scale.md), all three improved the architecture but only Ada and Hybrid forecast the effect correctly. These were the only two tasks with different success labels. A single small run gives little evidence for ranking researchers.

### Why can the best model still miss the task?

On `interactions.dnn.playbook-scale`, the two changes were normalizing input channels and removing a nonlinear activation from a ranker. Every researcher selected both changes. The table shows average held-out log loss across 24 seeds per workload. Lower is better.

| Workload | Starter | Normalize only | Linear only | Both | Additional gain from linearizing after normalization |
|---|---:|---:|---:|---:|---:|
| First | 1.8096 | 1.4252 | 1.7229 | 1.4224 | 0.0029 |
| Second | 1.7409 | 1.2930 | 1.6228 | 1.2785 | 0.0145 |

On the first workload, removing the activation alone saved 0.0867 in log loss. With normalization already in place, the same change saved 0.0029. Both paired intervals supported **antagonism**, meaning the joint gain was smaller than the sum of the individual gains. Ada and Hybrid predicted that before testing. Bo predicted synergy. All three earned a confirmed model gain, and two earned a correct forecast.

To inspect this example, run `python -m benchmark replay --sample --html sample.html`. Open the file and type `playbook` into the search field.

### How to read the totals

- **Scored / assigned** shows how many tasks received a success label. An unresolved interaction has a null success for every researcher. It contributes to assigned coverage and measured architecture gains. It contributes no win, tie or loss on forecasts.
- **Confirmed** measures a practical model gain. **Supported** additionally requires the paired 95% interval to clear the relevant threshold. A diagnosis can fail despite a confirmed gain. The model assessment on Interactions uses the primary pack and the forecast uses both.
- **Discovery points** measure the size of a gain on the weaker workload. Retaining the incumbent earns zero and a severe regression earns −100.
- **Comparisons** in `--json` report wins, ties and losses on resolved tasks, the difference in percentage points and a two-sided exact sign test over discordant task outcomes. With no discordances the test is omitted as null. These are descriptive, unadjusted comparisons. Related workloads can violate independence. Refit seeds are never counted as separate research decisions.

## Check the evidence

When you use `python -m benchmark run`, the evaluator folder holds `plan.json`, workload commitments in `packs.json`, locks in `receipts.json`, task sessions and raw judge records. Keep that folder private. Only `result.json` is designed for sharing. Review it before distributing it.

The [result reader](../benchmark/autoresearch/results_card.py) requires exactly the registered tasks in the plan, a complete set of researchers per task, the expected budgets, matched histories, paired refit arrays and distinct workload commitments where required. The file carries registered architecture choices, Discovery design digests, validation scores, model sizes, predictions and numerical test results. It excludes model code, prompts, private seeds and input examples.

```bash
python -m benchmark replay "$work/all/result.json" --require-all --verify
```

Use `--require-all` when reviewing a claim about the entire 240-task catalog. The CPU option `--verify` rebuilds the task catalog, checks registered settings and tie breaks, then recalculates outcomes from saved measurements without training or executing a submitted agent. Offline replay checks the file and aggregates reported labels. To compare to a receipt kept separately, add `--sha256` followed by the printed digest. The digest covers canonical JSON with its own checksum field omitted. It detects accidental change. It cannot establish who ran an experiment or what a researcher saw.

## Submit a result

Use the [result template](../.github/ISSUE_TEMPLATE/result.md). Include the commit, evaluation conditions, agent revision, full task list, prompts, tools, inference and training costs, failures and whether code was reviewed. For a public comparison, include a command such as `python -m benchmark replay result.json --verify --html comparison.html`. Share the result file and its independently recorded digest after the evaluation closes. Clearly label subsets and incomplete attempts. Keep credentials, private packs and sensitive prompts out of the public report.

For a comparative claim, freeze each agent before evaluation. Give them the same edit and inference budgets, then repeat on independent draws and report every run. Use the same workload for paired comparisons within a round. Report by suite and family. Analyze repeated seeds and related tasks as groups. A fresh test draw measures sensitivity to that workload. Public task descriptions and worked examples can already be familiar to a model.

## Scope and limits

The seven families cover dense networks, generative retrieval, sets, small language models, tabular, temporal and vision workloads. Task pages document their inputs and sources, including simulations and transformations. These are small CPU experiments. They do not establish large-scale training gains or production latency. Search has a public test set. Private packs protect particular draws while the underlying tasks remain public. Plateau examples were selected to leave validation headroom. Their success rate does not estimate the frequency of naturally occurring plateaus.

Keep the [56 heuristic targets](../benchmark/heuristics/README.md), [24 ranking tradeoffs](../benchmark/tradeoffs/README.md), [12 harnesses](../benchmark/harnesses/README.md) and [178 proposal cases](../benchmark/proposals/README.md) on separate scorecards. Some reuse underlying workloads or case material. Their counts should never be added to 240.

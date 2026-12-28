# Record and compare experiments

Instinct can keep your validation experiments in one local SQLite file, called a ledger. Use it to answer three questions.

- What changed in the model?
- When did the change help, and when did it hurt?
- How much training did it take to find the best result?

Each trial is one record. A trial can name an earlier successful trial in the same run as its baseline, and Instinct compares the two. It works offline with Python 3.10 or newer and needs no server or tracking service.

Run the commands from the root of a checkout. If you [installed the package](docs/quickstart.md#try-the-assistant), type `instinct` in place of `python -m core`.

## Try it: one change, two outcomes

```bash
python -m core memory seed
python -m core memory stats
python -m core memory compare --study tutorial --model dnn --config '{"edit":"no_pop"}'
```

`seed` runs a small [simulation](core/tutorial.py) on your machine and saves 60 validation scores in `.grove/memory.sqlite3`. It trains no neural networks. `compare` then shows what happens when the popularity feature is removed.

| Population | Reference NDCG@10 | Without popularity | Paired change | Seeds improved |
|---|---:|---:|---:|---:|
| Synthetic tail | 0.30683 | 0.53255 | +0.22572 | 3/3 |
| Synthetic head | 0.67511 | 0.51580 | −0.15930 | 0/3 |

The same change helps one group and hurts the other. The ledger keeps both results, so an agent sees the conflict before it repeats the experiment.

<details>
<summary>How the simulation works</summary>

The two populations reward popularity in opposite directions. Each seed creates 128 lists of 20 candidates with one relevant item. Five scoring functions rank the same candidates. The `dnn` and `gr` labels stand for two artificial levels of noise in the title score. The table uses `dnn`, and its reference is the noisy title score plus 0.65 times popularity. These numbers only illustrate the tool.

</details>

Keep practice data away from real runs. `memory --db PATH` uses a different file.

## Record a new experiment

This function tests two learning rates with your own trainer. `ExperimentMemory(path)` writes to a file. Without a path, the ledger disappears when the program ends. The example uses the installed name `instinct_core`. In a checkout, import `core` instead.

```python
from instinct_core import ExperimentMemory, Sources

def evaluate(fit, *, run, dataset, split_id, model, seed, source_file):
    context = dict(run=run, dataset=dataset, split_id=split_id, model=model,
                   seed=seed, metric="ndcg@10", direction="max",
                   conditions={"epochs": 5, "batch_size": 256})
    code = Sources(".").cite(source_file)
    with ExperimentMemory(".grove/live.sqlite3") as memory:
        for step, lr in enumerate([0.003, 0.01], 1):
            with memory.track(**context, id=f"{run}/{step}", step=step,
                              baseline=f"{run}/1" if step == 2 else None,
                              hypothesis=f"Train with AdamW at {lr}",
                              config={"lr": lr}, patterns=["learning-rate"],
                              playbooks=["sequence/lr"], sources=[code]) as trial:
                # The trainer calls log(train_loss=..., val=...) after each epoch.
                score, recall = fit(lr=lr, seed=seed, epochs=5, batch_size=256,
                                    log=trial.log)
                trial.finish(score, recall=recall)
        return memory.trace(run)
```

- **Compare like with like.** Keep the same context and seed for a candidate and its baseline. Use a new run ID for each extra seed.
- **Point to the code.** `source_file` must be an existing file. The ledger stores its fingerprint so you can check it later.
- **Add costs it can't see.** The tracker measures CPU time and elapsed time in seconds. It misses GPUs and child processes, so set `trial.cost["gpu_seconds"]` or `trial.cost["usd"]` yourself.
- **Keep the failures.** For a run over budget, call `trial.reject("Exceeded CPU budget", "late")`. If your code raises an error, the ledger saves the reason and passes the error on. Ending without a score records an invalid trial and raises an error. Read the error text before you share a ledger.

[`examples/agent_memory.py`](examples/agent_memory.py) has an adapter you can copy. Run it with `python -m examples.agent_memory`.

### From the command line

Use `python -m core memory record trial.json`, or pipe one JSON object to `python -m core memory record`. A minimal completed record looks like this.

```json
{"id":"run42/1","run":"run42","step":1,"dataset":"example","split_id":"example-v1","model":"gr","seed":42,"hypothesis":"Starter","score":0.03}
```

| Field | What to put there |
|---|---|
| `split_id` | A stable fingerprint of the training and validation split |
| `baseline` | The ID of the earlier trial to compare with |
| `config` | What you changed |
| `conditions` | The training settings you held fixed |
| `exposure` | Other datasets seen during development |
| `ordered` | `false` for a grid with no particular order |
| `status` and `reason` | Required for a failed trial, along with a null `score` |

In Python, `Trial(...).record()` builds a full version 1 record. [All fields and checks](core/memory/records.py)

### Import and export

```bash
python -m core memory --db .grove/team.sqlite3 init
python -m core memory export --study tutorial -o .grove/tutorial.jsonl.gz
python -m core memory --db .grove/team.sqlite3 import .grove/tutorial.jsonl.gz --source .
python -m core memory --db .grove/team.sqlite3 verify --source .
```

An import adds all of the records or none of them. Importing the same file twice is safe. The import stops if an ID already exists with different content, a run changes its context, a step doesn't increase, or a baseline is missing, failed or from another run.

Exports include every baseline a trial depends on, even when your filter picks only the candidate. Use a new filename each time.

## Look up evidence before writing code

```bash
python -m core ask ranking "remove popularity bias" --memory .grove/memory.sqlite3 --model dnn -k 2
python -m core memory search "description" --study tutorial --model gr -k 1
python -m core memory search --outcome regressed --playbook ranking/no_pop
python -m core memory show tutorial/synthetic-head/gr/7/no_pop
```

With `--memory`, `ask` returns the usual notes plus matching experiments and the ledger snapshot it used.

| Command | What you get |
|---|---|
| `search` | Ranked groups of trials with gains, conditions, per-seed results, failures, cost and code citations |
| `compare` | Every matching comparison, split by dataset, model, change and reference |
| `stats` | The number and cost of the trials that match your filters |
| `show` | One trial with its loss or validation curve and source fingerprints |
| `trace` | The best score so far, its trial, total cost and the first step that reached a target |
| `graph` | A searchable catalog built from the trials, plus the records behind it |

Narrow the results with `--study`, `--dataset`, `--split-id`, `--model`, `--metric`, `--run`, `--config`, `--pattern`, `--playbook`, `--status`, `--outcome`, `--max-cpu`, `--as-of` or `--exclude-dataset`.

- `--config` matches the top-level JSON fields you supply.
- `--outcome` and `--status` select a whole group, so you also see the seeds that disagree.
- `--max-cpu` skips trials without a measured CPU time. It can favor faster seeds, so check how many observations are left.

## How comparisons work

**A positive gain always means better,** even when a lower score is the goal.

Trials belong to the same group only if they share the study, dataset, split, model, metric, direction, step, conditions, exposure, proposal, tags, configuration, code and matching baseline.

- **Average.** It covers completed comparisons only. `gain_sd` is the spread of the paired gains. It needs at least two seeds with one observation each, and it describes these trials only.
- **Several changes at once.** The result measures the whole bundle.
- **Failures.** A timeout, late result, rejected proposal or error uses up its slot and can't become the best trial. Ties keep the earlier winner.
- **Progress.** `trace` reports the mean best score after each step (AUBC). It is null if the first trial failed. `--target` is an absolute score.
- **Missing costs.** A running total is unknown from the first missing value on. Totals in `stats` and `compare` say how many values they include.
- **Search order.** Results are ranked by matching words in the proposal, tags, configuration, playbook IDs, outcomes and failure reasons. A matching note adds 0.15 to the normalized score. Ties go to the group with more seeds, then to the trial ID. The score measures relevance, not confidence.

## Connect results to code

`memory graph` turns a study into a catalog that `ask` can search. Each topic leads to the changes that were tested, the trials behind them and the code.

```mermaid
flowchart TD
    A["L1 · Compare synthetic head scores"] --> B["L2 · Remove popularity"]
    A --> C["L2 · Add description"]
    B --> D["Three regressions"]
    C --> E["Three improvements"]
    B --> F["Matched reference trials"]
    C --> F
    D --> G["Measurement and code spans"]
    E --> G
    classDef topic fill:#dff5ec,stroke:#448873,color:#123b33
    classDef edit fill:#e8efff,stroke:#557cb6,color:#163655
    classDef data fill:#fff2dc,stroke:#ba8d4c,color:#4b3719
    class A topic
    class B,C edit
    class D,E,F,G data
```

```bash
python -m core memory graph --study tutorial -o .grove/tutorial.json
python -m core verify .grove/tutorial.json --source .grove
python -m core ask .grove/tutorial.json "dnn synthetic head popularity" -k 1
python -m core memory verify --source .
```

`verify` checks the exported records and every line the catalog cites. `memory verify` compares the original files with their stored SHA-256 fingerprints, so point it at the checkout they came from. Trials without a citation are allowed and counted separately.

To add a permanent GitHub link to a citation, use `Sources(root, "owner/repo", commit_sha).cite("fit.py", 10, 40)`. In a compressed log, the line numbers refer to the uncompressed text.

## Keep evaluations independent

For a blind evaluation, start with an empty ledger or one that holds only permitted results. Keep the tutorial database away from benchmark and production experiments.

```bash
python -m core memory export --exclude-dataset synthetic-head -o .grove/transfer.jsonl
```

To freeze what an agent can see, call `cutoff = memory.snapshot()` and pass `as_of=cutoff` to queries and exports. The cutoff is a position in the ledger, not a time. Give the agent only the approved data, in an isolated workspace.

The ledger rejects test splits and fields that are explicitly named as held out. Check free text, exposure notes and related datasets yourself.

`memory trace RUN` works for ordered runs only, and the tutorial's trials are unordered. To learn from architecture experiments without touching held-out data, see [learning from experiments](benchmark/combined/EXPERIENCE.md).

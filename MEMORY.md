# Experimental memory

An agent can now ask three questions together. What changed in the model? Under what conditions did it work or fail? How much training did it take to find the best result?

ModelGrove stores one validation trial per record. An explicit baseline links each comparison to an earlier successful trial in the same run. The SQLite ledger works offline with Python 3.10 or later. It needs no server, model API or tracking service.

## Try a decision with conflicting evidence

Run from the repository root, or install with `python -m pip install .` and use `modelgrove` in place of `python -m modelgrove`.

```bash
python -m modelgrove memory seed
python -m modelgrove memory stats
python -m modelgrove memory compare --study pilot --model dnn --config '{"edit":"pop"}'
```

The pilot added `0.6 * log(1 + training item count)` to each inference score. The reference was the same DNN with AdamW at 0.01. The table gives three-seed means on validation.

| Dataset | Reference NDCG@10 | With popularity | Paired change | Seeds improved |
|---|---:|---:|---:|---:|
| MovieLens 1M subset | 0.02494 | 0.02735 | +0.00241 | 3/3 |
| Amazon Patio | 0.05024 | 0.04529 | −0.00496 | 0/3 |

An agent deciding whether to add popularity can inspect the [exact scoring change](benchmark/native/pilot.py#L50-L64) and [paired observations](benchmark/native/results/pilot.csv). Keep a matched control on a new dataset. Three seeds give limited evidence about transfer.

## Retrieve evidence before writing code

```bash
python -m modelgrove ask sasrec "How should I set the learning rate?" \
  --memory .grove/memory.sqlite3 --study grid --dataset music --model slm -k 2
python -m modelgrove memory search "normalized pairs" --study pilot --model gr -k 1
python -m modelgrove memory search --study native --status timeout --model gr -k 2
python -m modelgrove memory search --study grid --outcome regressed --playbook sasrec/dropout
python -m modelgrove memory show native/Q2/music/gr/7
python -m modelgrove memory trace native/J1/ml100k/gr --target 0.08
```

`ask --memory` returns the original implementation hits, the ledger snapshot and the experimental evidence. Without the option, `ask` keeps its original output. Experiment search uses BM25 on the proposal, tags, configuration, playbook IDs, outcomes and failure reasons. A matching implementation hit adds 0.15 to the normalized lexical score. The tie breakers are distinct seed count and trial ID. Relevance has no accuracy or confidence interpretation.

| Operation | What an agent gets |
|---|---|
| `search` | Ranked groups with gains, conditions, per-seed results, failure reasons, cost and code citations |
| `compare` | All matching contrasts, kept separate by dataset, split, model, intervention and reference |
| `stats` | Counts and costs of individual trials matching the filters |
| `show` | One trial, including any recorded loss or validation series and full source hashes |
| `trace` | Running best, incumbent trial, cumulative costs, first step at the requested target and mean running best (AUBC) |
| `graph` | Standard L1/L2/evidence JSON and a portable JSONL file of its underlying records |

Filter on `--study`, `--dataset`, `--split-id`, `--model`, `--metric`, `--run`, `--config`, `--pattern`, `--playbook`, `--status`, `--outcome`, `--max-cpu`, `--as-of` or `--exclude-dataset`. The config filter matches the supplied top-level JSON fields. A CPU limit excludes trials without a measured CPU time. It can select faster seeds, so check the number of remaining observations.

A **gain** is the candidate score minus its matched reference for maximization and the reverse for minimization. Positive always means better. Grouping requires matching study, dataset, split, model, metric, direction, step, conditions, exposure, proposal, tags, configuration, code spans and corresponding baseline identity. An outcome or status filter on a group returns all its eligible observations, including contradictory seeds. The mean uses completed comparisons. `gain_sd` is the sample standard deviation of paired gains when there are at least two distinct seeds and one observation per seed. It is descriptive. A multi-edit change measures the bundle.

A timeout, late result, rejected proposal or exception consumes its search slot. It cannot replace the incumbent. Ties keep the earliest winner. AUBC averages the best score after each observed step. It is null if the first trial failed and has no incumbent. The target is an absolute score. A missing cost makes that cumulative unit unknown from that step on. Timing totals in `stats` and `compare` include the number of observed values.

## Record a new experiment

For a durable store use `ExperimentMemory(path)`. With no path it lives in memory for the duration of the session. The following adapter calls your trainer once per proposal. Pass an existing code file to capture its implementation. Keep the same context and seed for the candidate and its reference. Use another run ID for each additional seed.

```python
from modelgrove import ExperimentMemory, Sources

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
                              playbooks=["sasrec/lr"], sources=[code]) as trial:
                # The trainer calls log(train_loss=..., val=...) after each epoch.
                score, recall = fit(lr=lr, seed=seed, epochs=5, batch_size=256,
                                    log=trial.log)
                trial.finish(score, recall=recall)
        return memory.trace(run)
```

The tracker measures process CPU time and elapsed wall time in seconds. Child process and GPU usage need separate instrumentation. Supply external measurements through `trial.cost["gpu_seconds"]` or `trial.cost["usd"]`. Call `trial.reject("Exceeded CPU budget", "late")` for an over-budget result. Exceptions are logged with their reason and re-raised. Review exception text before sharing a ledger. A normal exit without a score records an invalid trial and raises an error.

The [agent example](examples/agent_memory.py) includes a reusable adapter. Run `python -m examples.agent_memory` to inspect real evidence without training.

### Import and export

```bash
python -m modelgrove memory --db .grove/team.sqlite3 init
python -m modelgrove memory export --study pilot -o .grove/pilot.jsonl.gz
python -m modelgrove memory --db .grove/team.sqlite3 import .grove/pilot.jsonl.gz --source .
python -m modelgrove memory --db .grove/team.sqlite3 verify --source .
```

Use `memory record trial.json` or pipe one JSON object to `memory record`. A minimal completed record looks like this.

```json
{"id":"run42/1","run":"run42","step":1,"dataset":"example","split_id":"example-v1","model":"gr","seed":42,"hypothesis":"Starter","score":0.03}
```

Use `Trial(...).record()` for a full version 1 record. See [the schema and checks](modelgrove/memory/records.py). Supply a stable fingerprint of the training and validation split as `split_id`. Mark unordered grids with `ordered=false`. Put the variable intervention in `config` and fixed training conditions in `conditions`. Identify other datasets seen during development in `exposure`. Every failed record needs a status, a reason and a null score.

Batches commit atomically. Identical IDs and content are safe to import again. Conflicting IDs, changed run context, non-increasing steps and missing or failed references abort the batch. Exports include required baseline chains in insertion order, even when the filters select only a candidate. Use a new filename for each export.

## Connect the graph and verify sources

```mermaid
flowchart TD
    A["L1 · Improve DNN on Patio"] --> B["L2 · Add popularity"]
    A --> C["L2 · Use normalized pairs"]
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
python -m modelgrove memory graph --study pilot -o .grove/pilot.json
python -m modelgrove verify .grove/pilot.json --source .grove
python -m modelgrove ask .grove/pilot.json "DNN Patio popularity" -k 1
python -m modelgrove memory verify --source .
```

Graph verification checks the exported JSONL file and each cited line. Memory verification checks the original files against whole-file and line-range SHA-256 fingerprints. For compressed logs the range uses decompressed lines. `Sources(root, "owner/repo", commit_sha).cite("fit.py", 10, 40)` adds a pinned GitHub link. Supply the appropriate checkout for the original files. Local trials may be uncited. Verification counts them separately.

## Add the Patio feature comparisons

Run `python -m modelgrove memory seed --study patio` to load 108 additional validation scores from [the Patio screen](benchmark/patio/README.md). Plain `memory seed` still loads the original 4,626 records. The new study reuses nine fitted networks for twelve scoring policies each. Its CPU field counts ranking from shared logits. The original log reports fit and logit cost once per model and seed, repeated on each related row. Deduplicate that cost before accounting. Description encoding and feature preparation are excluded.

Use `--study patio` for the screen or `--study pilot --dataset patio` for the earlier design. A standalone `ask patio` retrieves implementation evidence. Adding `--memory PATH` scopes experiment retrieval to the Patio dataset unless you explicitly select another dataset.

## Keep evaluations independent

The archive is for retrospective analysis. **Do not give the full archive to a blind evaluation agent.** Start with an empty database or provision only prior permitted observations.

```bash
python -m modelgrove memory --db .grove/prior.sqlite3 seed --study pilot
python -m modelgrove memory --db .grove/prior.sqlite3 stats
python -m modelgrove memory export --exclude-dataset ml100k -o .grove/transfer.jsonl
```

Freeze a ledger with `cutoff = memory.snapshot()` and pass `as_of=cutoff` to queries or exports. A cutoff is a local insertion sequence, independent of wall time. Restrict the agent to the resulting approved data in an isolated workspace. Filters alone cannot enforce isolation if it can open the unrestricted ledger, package, links or repository.

The archive builder takes validation scores only. The schema rejects test splits and explicitly named held-out metric fields. It cannot detect mislabelled scores or inspect free text for leakage. Exclusion uses exact dataset IDs plus declared exposures. Each native agent saw the three target datasets together, so excluding one removes every native session. Related domains can still overlap. Excluding MovieLens 100K leaves the MovieLens 1M subset. For a movie-domain holdout, omit both releases.

## What the archive establishes

| Study | Trials | Comparison and available measurements |
|---|---:|---|
| [Pilot](benchmark/native/results/pilot.csv) | 162 | MovieLens 1M subset and Patio. Compare learning rate with the starter, then other changes with the higher rate. Timing exists only for replay batches of nine fits. |
| [Grid](benchmark/results/validation.csv) | 864 | MovieLens 100K, Instruments and Music. Compare each recipe with recipe zero. Five epoch losses and validation scores, plus wall time. |
| [Native GPT](benchmark/native/README.md) | 3,600 | Same three targets. Compare each proposal with the starter. 180 ordered searches, CPU costs, losses when available and final validation scores. |

The two fixed designs have no adaptive search order. Only the native study supports search trajectories. Native pattern tags are keyword matches on agent descriptions. Related playbook IDs are pointers to implementation guidance. Check the cited program before attributing an effect to any one pattern.

The [audit](benchmark/memory/audit.json) reproduces 80 mean-best scores and 80 fractions reaching 90% of the best observed improvement across matched arms. The largest absolute difference is below 5 × 10⁻¹¹. That target uses future observations and is only suitable for retrospective analysis. The replay validates the stored history. A prospective test on new tasks is still needed to estimate the value of giving agents this expanded memory.

Rebuild and verify from the pinned benchmark inputs in this checkout.

```bash
python -m scripts.build_memory
python -m benchmark.memory.audit
python -m unittest discover -s tests -v
```

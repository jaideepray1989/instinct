# Evaluate a research agent

An agent can be a person, an LLM or a program that proposes a model change. Instinct supplies the task, training loop and scorer. You control the agent and the information it receives.

| Research question | Start here | Main outcome |
|---|---|---|
| Can the agent choose a model that generalizes to a shifted workload? | [Run a blind Transfer trial](#run-a-blind-transfer-trial) | Held-out gain over the starter |
| Can it design a better architecture in six experiments? | [Hard Discovery](#hard-discovery) | Confirmed improvements and mean points across 50 tasks |
| Can it identify a change that previously worked? | [Research Proposals](#research-proposals) | Rank of the measured winner among five ideas |

Use the [CPU setup](quickstart.md#train-and-score-a-model) for training. Run the examples from the checkout root in Bash. **Keep this guide on the evaluator side.** It includes an example intervention. The [evaluation protocol](../benchmark/autoresearch/PROTOCOL.md) describes data access and the limits of the small CPU workloads.

## Run a blind Transfer trial

Two storefronts use different product codes. Your agent will choose how a generative retrieval model uses twelve interactions to recommend one of 64 products. Higher NDCG@10 means that the correct item tends to rank closer to the top.

### 1. Prepare the evaluator

Use an operator account on a machine the agent cannot access. Keep the same shell for the following steps. Save the printed directory name and pack commitment in your evaluation log.

```bash
set -o pipefail
round=$(mktemp -d "$HOME/instinct-transfer.XXXXXXXX")
echo "$round"
git rev-parse HEAD > "$round/revision.txt"
python -m pip freeze > "$round/environment.txt"
task=transfer.gr.cross-store
python -m benchmark.autoresearch provision "$round/pack" --suite transfer | tee "$round/pack.txt"
python -m benchmark.autoresearch export "$task" "$round/packet"
python -m benchmark.autoresearch start "$task" "$round/run.json" | tee "$round/starter.json"
```

The **pack** contains private test data and refit seeds. The **packet** contains `TASK.md`, `task.json`, `model.py` and `data.npz` with training and validation examples. Send only the packet contents and the starter's public validation feedback to an isolated agent. Keep the checkout, answer pages, writable session, credentials, private pack and other agents' outputs with the operator.

### 2. Ask for one experiment

Give the agent this instruction with the packet. Use a fresh context without repository access or web search.

> Read TASK.md and task.json. Use only the supplied data. Propose one complete choice dictionary using the allowed values for every axis, including unchanged ones. Return it as choice.json. In hypothesis.txt explain the mechanism, the expected metric change and what would make you reject it. Wait for validation feedback before proposing another experiment.

Copy the two responses as plain files into `$round` after checking their contents. For an **offline rehearsal**, use the two commands below to stand in for an agent. Skip this block when collecting real responses.

```bash
cp benchmark/autoresearch/configs/examples/transfer.gr.cross-store.json "$round/choice.json"
printf '%s\n' 'Store-aware history should improve NDCG. Reject if validation does not improve.' > "$round/hypothesis.txt"
```

Measure the proposal with the same optimizer and two validation seeds used for the starter.

```bash
python -m benchmark.autoresearch trial "$round/run.json" \
  --hypothesis "$(cat "$round/hypothesis.txt")" \
  --config-file "$round/choice.json" | tee "$round/trial-2.json"
```

The rehearsal should move mean validation NDCG@10 from about 0.751 to 0.910. For a longer run, return the validation scores, fit traces and any sanitized error to the agent. Repeat with a new choice and hypothesis, numbering feedback files by trial. The starter uses one of eight slots. A failed or duplicate submission consumes a slot. Inspect the session after an error before retrying.

### 3. Lock before scoring

By default, lock chooses the best eligible validation trial. To test the agent's own selection, agree on that rule in advance and use `lock "$round/run.json" --pick N` with its chosen trial number. Record each lock receipt independently. Lock every participant before scoring anyone.

```bash
python -m benchmark.autoresearch lock "$round/run.json" | tee "$round/lock.txt"
receipt=$(awk '/^Commitment / {print $2}' "$round/lock.txt")
python -m benchmark.autoresearch score "$round/run.json" \
  --pack "$round/pack" --commitment "$receipt" --out "$round/score.json"
```

Pass the **lock receipt** to `--commitment`. The pack commitment identifies the workload and serves a separate purpose. Score each locked submission once, using the same private pack for all agents in this round. Draw new packs for later rounds.

### 4. Read the result

Start with `selected`, `metric`, `baseline` and `final` in `score.json`. Pair the two arrays by index. Each pair shares a refit seed and workload. The private data changes each round, so test values will vary.

| Field | What to report |
|---|---|
| `assessment.delta` | Signed gain over the reference. Positive favors the selection, including for losses. Keep each metric in its own units. |
| `assessment.confirmed` | For this task, NDCG@10 rose by at least 0.002 on both validation and test, with at least two of three test pairs improving. |
| `assessment.supported` | The gain also cleared the threshold at the lower bound of the 95% paired interval. Three refits describe initialization variation on one workload. |

Check the [scoring rules](../benchmark/autoresearch/SCORING.md) for different thresholds and size constraints. A [Plateau continuation](../benchmark/autoresearch/README.md#resume-a-stalled-search) uses four supplied trials and four new proposals. Read `plateau.confirmed` to check for a break over the incumbent. The top-level `gain` still compares with the starter.

## Hard Discovery

Follow the [runnable Discovery example](../benchmark/autoresearch/RESEARCH.md#discovery) for provisioning, export and scoring with two distinct packs. Replace the supplied demonstration model with your agent's reviewed PyTorch implementation of `build(task)`. Each run starts with a starter at trial 1 and a strong incumbent at trial 2. For a six-experiment comparison use trials 3–8 on every task and record failed attempts. A valid edit is required before locking. Selecting the incumbent earns zero points.

**Review code before execution.** Python submissions run in the evaluator process. Inspect the complete model for external access, hidden state, use of evaluator metadata and violations of the input or resource contract. Keep untrusted agents isolated. Use the JSON workflow above when independent code review is unavailable. [Trust boundary](../benchmark/autoresearch/PROTOCOL.md#trust-boundary)

Judge progress against trial 2. Confirmation requires a 3% relative reduction in NLL or RMSE, or an absolute NDCG@10 increase of 0.005, on validation and on **each** pack. The model must win at least two of three paired refits per pack and avoid severe regressions. Report `assessment.points` alongside the pass count. The weaker pack determines points, and a severe regression scores −100. [Exact formula](../benchmark/autoresearch/SCORING.md#hard-discovery) · [Calibration on frozen two-edit submissions](../benchmark/autoresearch/DISCOVERY.md)

### Compare memory policies

Keep prompts, model settings, test packs and trial budgets matched. For each policy maintain a separate validation ledger. Release a snapshot only after all tasks in that arm finish the same pair of edits. Exclude target exposures, future trials and private outcomes. Log retrievals, abstentions, token use and inference cost.

With [complementary generation](../benchmark/combined/COMPLEMENTARY.md), draft the next two ideas independently. At trials 4 and 6, check whether the last pair stalled. On a stall the review can replace only the second idea. This keeps the lead and the six-edit budget intact. The agent must implement and test the chosen ideas. [Build the ledger](../benchmark/combined/EXPERIENCE.md) · [Inspect a published Plateau study](../benchmark/combined/RESULTS.md)

## Research Proposals

The [205 historical cases](../benchmark/proposals/README.md) evaluate ranked suggestions against recorded interventions. The following commands use the 106-case OSS collection. Verify its measurements and answer keys offline first.

```bash
python benchmark/proposals/oss/bench.py validate
```

For a live test, set `PROPOSER` and `JUDGE` to [provider-prefixed model IDs](../benchmark/proposals/archive/original/README.md#run-it) and configure credentials in the operator environment. These calls send prompts to the configured providers and can incur charges. Keep the proposer and judge in separate contexts with tools disabled. Start with one case.

```bash
bench=benchmark/proposals/oss/bench.py
out=$(mktemp -d "$HOME/instinct-proposals.XXXXXXXX")
python "$bench" run --model "${PROPOSER:?Set PROPOSER}" --case oss-q084 --out "$out/ideas.jsonl"
python "$bench" judge "$out/ideas.jsonl" --judge "${JUDGE:?Set JUDGE}" --out "$out/judged.jsonl"
python "$bench" report "$out/judged.jsonl"
```

For proposals generated elsewhere, replace the model argument with `--model replay:/path/to/replies.jsonl`. Each line needs `case_id`, `sample` and `text` containing the raw JSON response as a string. The judge still needs its own model. Before scaling up, [check the judge](../benchmark/proposals/oss/README.md#run-a-new-evaluation) against 318 calibration items.

**Win@1** measures how often the first proposal matches the measured winner. **Win@5** allows a match anywhere in the five. **MRR** averages the reciprocal rank of the first winning match, with zero for misses. An unmatched idea may be useful but lacks a measured outcome here. Score any extra memory suggestion separately as a recovery among original misses. Report the exact case IDs and exclusions for a 200-case subset.

## Report a comparison

For a worked example, rebuild the [published scorecard](../results/complementary/README.md) from [Discovery measurements](../results/complementary/discovery.csv) and [proposal matches](../results/complementary/plans.csv). The first command uses the standard library. The second uses the CPU environment to recheck the recorded paired refits and bootstrap intervals. Both run offline.

```bash
python -m scripts.scorecard
python -m scripts.scorecard --verify
```

Read the two denominators separately. A policy can improve more architectures while recovering no extra proposal matches. The original five ideas already covered 146 of 200 cases, leaving 54 opportunities for recovery. A reserve that repeats a winning mechanism on an already covered case earns no incremental credit.

For your own report, include the Git revision, dependency versions, model and effort settings, prompts, tools, budgets, task list, failed attempts, pack and lock receipts, and per-task results. Pair agents on the same tasks and show wins, ties and losses. Repeat with independent sessions and group related data sources when estimating uncertainty. Separate historical proposal matches, validation gains and held-out improvements. [Matched search controls](../benchmark/autoresearch/BASELINES.md) · [Published study methods](../benchmark/combined/README.md#design-and-limits)

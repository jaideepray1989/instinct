# Evaluate a research agent

You bring the agent. It can be a person, a language model or a program. Instinct supplies the task, the training loop and the scorer, and you control what the agent sees.

**Keep this page away from the agent.** It contains an example answer.

For a trusted Python policy, the [paired runner](benchmark.md#bring-your-own-researcher) automates the full loop. Use the isolated procedure below for a blind evaluation or a model producing unreviewed code.

| Question | Start here | Main result |
|---|---|---|
| Can the agent choose a model that still works when the data shifts? | [Blind Transfer trial](#run-a-blind-transfer-trial) | Held-out gain over the starter |
| Can it design a better architecture in six experiments? | [Hard Discovery](#hard-discovery) | Confirmed improvements and mean points across 50 tasks |
| Can it pick the change that worked in the past? | [Research Proposals](#research-proposals) | Rank of the measured winner among five ideas |

New here? Start with the Transfer trial. It walks through one complete evaluation.

To compare several policies on the same data and refit seeds, follow the [paired researcher example](../examples/researchers/README.md). It shows how to lock all three researchers' choices before scoring and trace the effect of a handoff.

For the first two, set up the [CPU environment](quickstart.md#train-and-score-a-model). Run everything from the checkout root in Bash. The [evaluation protocol](../benchmark/autoresearch/PROTOCOL.md) covers data access and the limits of small CPU workloads.

## Run a blind Transfer trial

Two online stores use different product codes. The agent decides how a generative retrieval model should use a shopper's last twelve interactions to recommend one of 64 products. The metric is NDCG@10. It is higher when the correct product ranks closer to the top.

[![The evaluator sends a packet and the starter score. The agent can submit up to seven choices with hypotheses and receive validation feedback. Only the evaluator uses the private pack after all choices are locked.](figures/blind-transfer.svg)](figures/blind-transfer.svg)

### 1. Prepare the evaluator

Work on an account or machine the agent can't reach. Stay in one shell for all four steps.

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

This creates two folders with similar names.

- The **pack** holds the private test data and refit seeds. It stays with you.
- The **packet** goes to the agent. It holds `TASK.md`, `task.json`, `model.py` and `data.npz` with training and validation examples.

Send the agent only the packet and the starter's validation result. Keep the checkout, answer pages, session file, credentials, pack and other agents' work to yourself. Write the printed folder name and pack commitment in your evaluation log.

### 2. Ask for one experiment

Start the agent in a fresh context with no repository access and no web search. Give it the packet and this instruction.

> Read TASK.md and task.json. Use only the supplied data. Propose one complete choice dictionary using the allowed values for every axis, including unchanged ones. Return it as choice.json. In hypothesis.txt explain the mechanism, the expected metric change and what would make you reject it. Wait for validation feedback before proposing another experiment.

Check the two files it returns, then copy them into `$round` as plain files.

**Only rehearsing?** These commands stand in for an agent. Skip them when you collect real answers.

```bash
cp benchmark/autoresearch/configs/examples/transfer.gr.cross-store.json "$round/choice.json"
printf '%s\n' 'Store-aware history should improve NDCG. Reject if validation does not improve.' > "$round/hypothesis.txt"
```

Now measure the proposal. It trains with the same optimizer and the same two validation seeds as the starter.

```bash
python -m benchmark.autoresearch trial "$round/run.json" \
  --hypothesis "$(cat "$round/hypothesis.txt")" \
  --config-file "$round/choice.json" | tee "$round/trial-2.json"
```

In the rehearsal, mean validation NDCG@10 should rise from about 0.751 to 0.910.

For a longer run, send the agent the validation scores, fit traces and any sanitized error. Then repeat with a new choice and hypothesis, and number the feedback files by trial. There are eight slots including the starter. Failed and duplicate submissions use one up, so inspect the session after an error before you retry.

### 3. Lock before scoring

Locking ends the search and picks the best eligible validation trial. To test the agent's own pick instead, agree on that rule in advance and run `lock "$round/run.json" --pick N`. Lock every participant before you score anyone, and store each receipt separately.

```bash
python -m benchmark.autoresearch lock "$round/run.json" | tee "$round/lock.txt"
receipt=$(awk '/^Commitment / {print $2}' "$round/lock.txt")
python -m benchmark.autoresearch score "$round/run.json" \
  --pack "$round/pack" --commitment "$receipt" --out "$round/score.json"
```

`--commitment` takes the **lock receipt**. The pack commitment from step 1 is something else: it identifies the test data. Score each locked submission once. Use the same pack for every agent in a round, and draw a new pack for the next round.

### 4. Read the result

Open `score.json` and start with `selected`, `metric`, `baseline` and `final`. The last two are lists. Compare them position by position, because each pair shares a refit seed and workload. The private data changes every round, so your test values will differ from anyone else's.

| Field | Meaning |
|---|---|
| `assessment.delta` | Gain over the starter. Positive is always better, even when the metric is a loss. Report it in the metric's own units. |
| `assessment.confirmed` | For this task, NDCG@10 rose by at least 0.002 on both validation and test, and at least two of three test pairs improved. |
| `assessment.supported` | The lower end of the 95% paired interval also cleared that threshold. Three refits only show how much one workload varies with the training seed. |
| `reference.share` | How much of the best menu design's gain you reached, from 0 to 1. It's empty when that design has no practical gain on the test data. |

Other tasks use different thresholds and size limits. See the [scoring rules](../benchmark/autoresearch/SCORING.md).

A [Plateau continuation](../benchmark/autoresearch/README.md#resume-a-stalled-search) starts from four supplied trials and leaves four for the agent. Read `plateau.confirmed` to see whether it beat the incumbent. The top-level `gain` still compares with the starter.

## Hard Discovery

The [runnable example](../benchmark/autoresearch/RESEARCH.md#discovery) covers setup, export and scoring with two separate packs. Replace its demonstration model with your agent's PyTorch implementation of `build(task)`.

**Review the code before you run it.** Python submissions run inside the evaluator's process. Look for external access, hidden state, use of evaluator metadata and anything that breaks the input or resource rules. Keep untrusted agents isolated. If nobody can review the code, use the JSON workflow above. [Trust boundary](../benchmark/autoresearch/PROTOCOL.md#trust-boundary)

Trial 1 is the starter and trial 2 is a strong incumbent. The agent gets trials 3 to 8. For a six-experiment comparison, use all six on every task and record the failures. You need at least one valid edit before you can lock. Choosing the incumbent earns zero points.

An improvement is confirmed when the model beats trial 2 on validation and on **each** pack:

- NLL or RMSE falls by at least 3%, or NDCG@10 rises by at least 0.005.
- At least two of three paired refits win on each pack.
- No refit regresses severely.

Report `assessment.points` next to the number of confirmed tasks. The weaker pack sets the points, and a severe regression scores −100. [Exact formula](../benchmark/autoresearch/SCORING.md#hard-discovery) · [Calibration with two-edit submissions](../benchmark/autoresearch/DISCOVERY.md)

### Compare memory policies

Give every policy the same prompts, model settings, test packs and trial budget. Then keep the memory clean:

- Give each policy its own validation ledger.
- Release a new snapshot only after every task under that policy has finished the same pair of edits.
- Leave out earlier exposure to the target task, future trials and private results.
- Log retrievals, abstentions, token use and inference cost.

With [complementary generation](../benchmark/combined/COMPLEMENTARY.md), the agent drafts its next two ideas on its own. At trials 4 and 6, check whether the last pair stalled. If it did, the review may replace the second idea only. The first idea and the six-edit budget stay the same, and the agent still has to build and test what it chose. [Build the ledger](../benchmark/combined/EXPERIENCE.md) · [See a published Plateau study](../benchmark/combined/RESULTS.md)

## Research Proposals

The [178 historical cases](../benchmark/proposals/README.md) compare an agent's ideas with experiments that were already run. No model is trained. The commands below use the 106 open-source (OSS) cases. First check the measurements and answer keys. This step is offline and needs no packages.

```bash
python benchmark/proposals/oss/bench.py validate
```

**The next step sends prompts to model providers and can cost money.** Set `PROPOSER` and `JUDGE` to [provider-prefixed model IDs](../benchmark/proposals/archive/original/README.md#run-it) and put the credentials in your own environment. Run the two models in separate contexts with tools turned off. Start with one case.

```bash
bench=benchmark/proposals/oss/bench.py
out=$(mktemp -d "$HOME/instinct-proposals.XXXXXXXX")
python "$bench" run --model "${PROPOSER:?Set PROPOSER}" --case oss-q084 --out "$out/ideas.jsonl"
python "$bench" judge "$out/ideas.jsonl" --judge "${JUDGE:?Set JUDGE}" --out "$out/judged.jsonl"
python "$bench" report "$out/judged.jsonl"
```

Already have the ideas? Use `--model replay:/path/to/replies.jsonl`. Each line needs `case_id`, `sample` and `text`, where `text` is the raw JSON response as a string. You still need a judge model. Before you scale up, [check the judge](../benchmark/proposals/oss/README.md#run-a-new-evaluation) against the 318 calibration items.

| Score | Meaning |
|---|---|
| **Win@1** | How often the first idea matches the measured winner |
| **Win@5** | How often any of the five ideas matches it |
| **MRR** | The average of 1 ÷ the rank of the first match, with zero for a miss |

An idea without a match may still be good. It just has no measured outcome here. Score an extra idea from memory separately, as a recovery among the original misses. If you use a subset, list the case IDs and what you left out.

## Report a comparison

Publish enough for someone else to repeat the work:

- Git revision and dependency versions
- Model, effort settings, prompts and tools
- Budgets, task list and failed attempts
- Pack and lock receipts
- Results for every task

Pair agents on the same tasks and show wins, ties and losses. Repeat with independent sessions. Group related data sources when you estimate uncertainty. Keep historical matches, validation gains and held-out improvements separate.

For a worked example, rebuild the [published scorecard](../results/complementary/README.md) from its [Discovery measurements](../results/complementary/discovery.csv) and [proposal matches](../results/complementary/plans.csv). Both commands run offline. The first needs no packages. The second needs the CPU environment and also rechecks the paired refits and intervals.

```bash
python -m scripts.scorecard
python -m scripts.scorecard --verify
```

Read the two parts separately, because a policy can improve more architectures without matching any extra plans. The first five ideas already covered 141 of 175 plans, which left 34 to recover. A sixth idea that repeats a winner on a covered plan earns nothing.

[Baselines to compare with](../benchmark/autoresearch/BASELINES.md) · [Methods of the published study](../benchmark/combined/README.md#design-and-limits)

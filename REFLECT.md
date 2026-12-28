# Review evidence before an experiment

`reflect` helps a coding agent choose its next experiment. It finds the code notes and past results that fit your task, gives the agent a short list of ideas, and checks the choice that comes back. The agent can turn down every idea.

`reflect` only reads evidence. It never edits code, trains a model, calls a language model or writes to your ledger.

| You want to | Use |
|---|---|
| Decide on one change | [Review one decision](#review-one-decision), the default |
| Let the agent try its own ideas before it sees any evidence | [Critique mode](#try-your-own-ideas-first) |
| Choose between architecture settings using results from related tasks | [Combined Reflection](#combined-reflection) |

## Review one decision

```mermaid
flowchart TD
    KB["L1 questions, L2 actions and source cards"] --> P["Evidence packet"]
    H["Compatible external trials"] --> P
    L["Named local validation run"] --> P
    P --> A["Coding agent checks local constraints"]
    A --> D{"Checked choice"}
    D -->|Abstain| B["Keep the baseline"]
    D -->|Select| T["Implement and validate one change"]
    T -->|Record attribution| L
```

Run this from the root of a checkout. It fills a fresh [practice ledger](MEMORY.md), asks for a review and sends back a decision.

```bash
python -m core memory --db .grove/tutorial-review.db seed
review_ranking() {
  python -m core reflect ranking "description brand" \
    --memory .grove/tutorial-review.db --dataset target --model dnn \
    --baseline '{"edit":"mixed"}' --conditions '{"slates":128,"candidates":20}' -k 3 "$@"
}
review_ranking > .grove/packet.json
python - <<'PYTHON' > .grove/choice.json
import json
from pathlib import Path
packet = json.loads(Path(".grove/packet.json").read_text())
ids = {candidate["id"] for candidate in packet["candidates"]}
print(json.dumps(dict(
    packet_id=packet["packet_id"],
    choice="ranking/description" if "ranking/description" in ids else None,
    why="Both artificial populations have a second text signal.",
    check="Compare NDCG on matched target slates with and without that score."
)))
PYTHON
review_ranking --decision .grove/choice.json
```

1. The first call returns a **packet**. It holds the ideas worth considering, the evidence for each one and a `packet_id`.
2. The short script plays the agent. It picks the description feature if that idea is on the list. In real work, your agent reads the packet and decides.
3. The second call checks that the decision belongs to this packet and that the idea is allowed. Nothing is trained.

The first call also makes a simple automatic pick, labelled `policy`. Remove it before you show the packet to an agent, so it doesn't steer the choice.

The [tutorial](core/tutorial.py) makes up its inputs and scores. For real decisions, use a ledger with your own measurements.

### What to ask your agent

Ask it to inspect the scoring code, the available inputs, the ways the idea could fail and the budget. Have it read `instructions`, `task`, `progress`, `candidates` and `blocked`. If important evidence is missing, it can ask a narrower question.

Send the decision with the same arguments as the first call. Use `--decision file.json`, or `--decision -` to read it from standard input.

### What a decision contains

| Field | What to write |
|---|---|
| `packet_id` | The ID of the packet the agent reviewed |
| `choice` | One candidate ID, or JSON `null` to choose nothing |
| `why` | Why the idea fits, the alternatives and the main doubt |
| `check` | The comparison to run, what stays fixed and the result that would settle it |
| `retest` | For an idea on `hold` only: what will be different this time |

A decision is rejected if it has unknown fields, an outdated ID, a blocked choice or no reason. That checks its structure and nothing more. Your agent and your harness are still responsible for the facts and the measurements. A packet ID shows that the evidence hasn't changed. It doesn't show who made the choice.

## Use it from Python

These examples use the [installed package](docs/quickstart.md#try-the-assistant), `instinct_core`. In a checkout, import `core` instead.

```python
from instinct_core import ExperimentMemory, reflect

def choose_edit(memory, coding_agent, run=None):
    report = reflect(
        "Which extra product signals could improve ranking beyond titles?",
        dataset="target", model="dnn", metric="ndcg@10", direction="max",
        graph="all", memory=memory, run=run,
        baseline={"edit": "mixed"}, conditions={"slates": 128, "candidates": 20},
        context="Measure both variants on the same simulated slates.",
        k=5, agent=coding_agent,
    )
    return report["decision"]
```

`coding_agent` is your function. It takes the packet as a dictionary and returns a decision. The packet it receives has no automatic pick in it.

- For two separate calls, pass `decision=...` in place of `agent=...`. With neither, you get the automatic pick.
- `context` is a note for the agent. The automatic pick ignores it.

### Record what happened

This function tests the chosen idea, saves the result and asks for the next decision.

```python
def run_trial(db, coding_agent, base_id, trial_id, step, evaluate):
    base = db.get(base_id)
    decision = choose_edit(db, coding_agent, run=base.run)
    if decision["choice"] is None:
        return decision
    with db.track(
        id=trial_id, run=base.run, step=step, baseline=base.id,
        dataset=base.dataset, model=base.model, seed=base.seed, split_id=base.split_id,
        conditions=base.conditions, study=base.study, exposure=base.exposure,
        metric=base.metric, direction=base.direction, ordered=base.ordered,
        hypothesis=decision["why"], **decision["trial_fields"],
    ) as trial:
        trial.finish(evaluate(decision))
    return choose_edit(db, coding_agent, run=base.run)
```

- **The baseline** must match the example: the target task, 128 slates of 20 candidates, the mixed config and NDCG@10.
- **Each trial** needs a new ID and a higher step.
- **`evaluate`** is your code. It records what it really ran and returns a validation score. If it raises an error, the ledger saves the failure and passes the error on. The next review sees it.
- **`trial_fields`** belong only on the trial that tested the chosen idea. If one experiment tests several ideas, log them as a bundle so no single idea gets the credit.

Keep the full packet and decision in your experiment log so you can review them later.

## Read the packet

Each idea has a status that tells the agent how strong the evidence is.

| Status | Meaning |
|---|---|
| `inspect` | There are notes about the code but no matching results. Check that the idea fits. |
| `probe` | Every matched result elsewhere improved, with at least two completed seeds in each group. Test it here. |
| `review` | Results conflict, or there are too few repeats. The agent can weigh the tradeoff. |
| `caution` | Nothing elsewhere improved. Continue only if the agent clearly chooses to. |
| `confirm` | Every linked result in your run improved. Check a new seed. |
| `hold` | Results in your run tied or got worse, with no win. A decision needs a retest plan. |
| `blocked` | It failed in your run, with no win. Find the cause first. It can't be chosen. |

### Which evidence counts

- **Notes.** Name a catalog, use `all`, or give the path to a catalog you trust. An idea from the notes carries its topics, guidance, checks, limits and source locations. An idea that comes only from experiments carries trial IDs for `memory show`. A shared topic doesn't prove that a note caused a result.
- **Results elsewhere.** A ledger is optional. Instinct reads it at a fixed snapshot and leaves out the target dataset, along with trials that declare exposure to it. It then matches the model, metric, direction and any baseline or condition fields you require. Use consistent dataset names and record exposure accurately. `--as-of` replays an earlier snapshot.
- **Your own run.** Results on the target task count only when you name the run with `run`. A `reflect:<id>` tag links a trial to a decision. A trial without a tag counts only if it tested exactly the same change, or if its hypothesis matches the action in one linked note word for word. A run uses one seed, so start another run to check that a result repeats.
- **Gains.** Positive always means better, even for a loss. Each dataset, split and configuration keeps its own estimate, and failed attempts stay visible. Compare times only if they were measured the same way.

Screen custom catalogs, agent context and input metadata yourself. `reflect` can't tell whether they reveal an answer.

<details>
<summary>How ideas are ranked</summary>

Matches below 25% of the best relevance score are dropped. Relevance is divided by the square root of one plus the number of ideas already chosen from the same source. You get up to `k` ideas to choose from and up to `k` blocked ones.

The automatic pick considers ideas with at least 60% of the best relevance. It prefers `confirm`, then `probe`, then `inspect`, and otherwise chooses nothing. These cutoffs are rules of thumb. Relevance is not a probability.

</details>

## Try your own ideas first

Evidence can narrow an agent's thinking too early. Critique mode waits. The agent designs and scores three experiments without the notes, and the best result becomes the reference. Only then does it see evidence, and it can ignore every suggestion. All ideas have to pass the same test.

```mermaid
flowchart TD
    A["Agent proposes three edits"] --> V["Validate against starter"]
    V --> W["Keep best local result"]
    W --> F{"Use Reflect?"}
    F -->|Yes| G["Filter by task, inputs and prior attempts"]
    G --> C["Optional ideas and counterevidence"]
    F -->|No| B["Agent proposes three follow-ups"]
    C --> B
    B --> S["Validate against current winner"]
    W --> K["Keep best validation score"]
    S --> K
```

### Run both rounds with `search`

Use `search` when your harness controls the proposals and the validation. Start with a fresh ordered run that holds one completed starter. The starter's config needs `signals`, the names of the inputs it uses.

```python
from instinct_core.autoresearch import search

# This mapping belongs to the runner. Keep it out of the first agent prompt.
scope = {
    "available": ["title", "desc", "pop", "graph"],
    "actions": {
        "ranking/description": {"add": "desc", "requires": ["title"]},
        "ranking/no_pop": {"drop": "pop"},
        "ranking/graph": {"add": "graph"},
    },
}

result = search(
    "Improve product ranking using the available catalog and reviewer signals.",
    memory=db, starter="target/dnn/starter",
    propose=coding_agent, evaluate=validate_config,
    scope=scope, baseline={"edit": "mixed"},
)
print(result["independent_winner"], result["winner"])
```

- **`coding_agent(question, history, evidence)`** returns three different proposals each time. A proposal is a dictionary with a `hypothesis` and a `config`, including its `signals`. The first call sees only the starter, and `evidence` is `None`. The second sees all the results so far and the filtered evidence. A follow-up based on a suggestion can include a `decision` with the [fields above](#what-a-decision-contains).
- **`validate_config(config)`** returns a finite score. Use the same validation data every time.
- **`search`** records each result, uses the best model from before the round as the baseline and keeps the earliest best score. If your evaluator raises an error, the error is saved and passed on.

Leave out `scope` to run without evidence. Use a new, clean run for each search. [The search tests](tests/test_critique.py) contain a full example with made-up scores, and the [architecture benchmark](benchmark/autoresearch/README.md) trains real models.

### Use critique mode in your own harness

After the first round, call `instinct_core.reflect(..., mode="critique", scope=scope, memory=db, run=run_id, baseline=...)`. On the command line, use `--mode critique --scope '<JSON>'`. Keep the dataset, model, metric, direction and conditions of the validation run, and pass `as_of` if you need to replay it.

The run must be ordered and begin with the starter. After that come at least three different completed hypotheses, each tagged `independent` and compared with the starter. Every trial needs `config["signals"]`. Keep playbooks and `reflect:` tags out of this first round.

- **You supply the scope.** It lists the inputs you can use, after you check limits such as coverage and cost. It also maps each known idea to one signal to add or drop, with any inputs the idea needs. Ideas without a mapping are left out. Only the top 20 matches are considered, so a relevant idea can be missed.
- **Suggestions must earn their place.** An idea has to be possible, untried in this run and backed by gains on at least two seeds in every matched group, with no contrary result.
- **Warnings are separate.** `counterevidence` shows at most one unfavorable or conflicting result about a choice the best model already makes. It can be a reason to test the model without that choice. It can't be selected.
- **Nothing is chosen for you.** The packet shows how far each trial is from the best score and how many ideas were rejected, with the reasons. Without an agent or a decision, `decision` is null. An empty list is a valid answer.
- **Isolation is up to you.** Use separate agent contexts. Keep notes, earlier decisions and held-out results out of the first round. The API checks the ledger and its tags. It can't tell what the agent read elsewhere, or prove that one signal caused an improvement.

## Combined Reflection

Use this mode when an agent can change specific architecture settings and you have validation results from related tasks. It brings paper notes and those results together. The [study](benchmark/combined/README.md) includes an [example you can run](benchmark/combined/README.md#inspect-a-decision) and a [comparison of three setups](benchmark/combined/RESULTS.md).

Call `reflect(..., mode="combined", graph=graph, scope=scope, k=2)`. You build the scope as a JSON object.

| Field | What it holds |
|---|---|
| `choices` | Each architecture setting, called an axis, with the different text values it can take |
| `trials` | At least two results, in order. Each has a full `config`, a finite validation `score`, a positive whole number of `elements` and `eligible` set to true or false |
| `track` | `quality`, or `perf` for model size |
| `incumbent` | The position of the leading eligible trial, counting from one |
| `actions` | Ideas to consider. Each has an `axis`, a `value`, the L2 ID of a note in `paper`, a description in `analogy` and a list of `contrasts` |

A contrast compares two trials on one related task.

| Field | What it holds |
|---|---|
| `donor`, `axis`, `metric` | The related task, the setting that changed and the task's metric |
| `before`, `after` | The setting's two text values |
| `from_trial`, `to_trial` | Two different positive trial numbers |
| `gains` | A gain for each matched validation seed, with at least two seeds. Positive means better |
| `size_delta` | One minus the ratio of new to old element counts |

The API checks the format. It rejects contrasts from the target task, duplicate pairs within an action and decisions made before the scope changed. You have to leave out held-out information, related datasets that overlap the target and comparisons that changed more than one setting. The [study adapter](benchmark/combined/protocol.py) builds a scope from the public trials and a [fixed list of source tasks](benchmark/combined/history.py).

The packet shows how each trial compares with the leader. For every untried idea, it gives the source links and the comparisons behind each count. A paper only suggests something to test, and mixed or negative results on related tasks stay visible. The agent answers with `packet_id`, `choice`, `why` and `check`, and it can choose nothing. No choice is made for you. Call `reflect` again after you record new trials.

To add [lessons from earlier architecture experiments](benchmark/combined/EXPERIENCE.md), pass both `memory=db` and `experience_study=name`. On the command line, use `--memory PATH --experience-study NAME`. Fix the ledger snapshot with `as_of` or `--as-of`. Leave all of these out to reproduce the original review.

## Paper notes for a stuck search

The [paper study](benchmark/paper_memory/README.md) uses the default mode with seven [catalogs of architecture notes](benchmark/paper_memory/graphs/). After four fixed validation trials, the researcher sees up to two notes. Each one says where the idea may not apply and suggests a test. The notes have the status `inspect`, because an abstract has no measurements to match. [Paired results](benchmark/paper_memory/RESULTS.md) · [30 arXiv sources](benchmark/paper_memory/PAPERS.md)
